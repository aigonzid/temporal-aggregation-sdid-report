"""Performance measures with Monte Carlo standard errors (Morris, White
and Crowther 2019) and paired comparisons across estimators or
resolutions.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

Z95 = 1.959963984540054


def _metrics(err: np.ndarray, se: np.ndarray) -> dict:
    # Point-estimate metrics and coverage can have different
    # denominators.
    valid_estimate = np.isfinite(err)
    errors = err[valid_estimate]
    standard_errors = se[valid_estimate]
    n_reps = len(errors)
    bias = errors.mean()
    emp_se = errors.std(ddof=1)
    mse = np.mean(errors**2)
    rmse = np.sqrt(mse)
    # Delta method: convert Monte Carlo uncertainty in MSE to the RMSE
    # scale.
    mcse_mse = np.std(errors**2, ddof=1) / np.sqrt(n_reps)
    valid_se = np.isfinite(standard_errors)
    covered = np.abs(errors[valid_se]) <= Z95 * standard_errors[valid_se]
    coverage = covered.mean() if valid_se.any() else np.nan
    return {
        "n": n_reps,
        "n_failed": int((~valid_estimate).sum()),
        "bias": bias,
        "mcse_bias": emp_se / np.sqrt(n_reps),
        "emp_se": emp_se,
        "mcse_emp_se": emp_se / np.sqrt(2 * (n_reps - 1)),
        "rmse": rmse,
        "mcse_rmse": mcse_mse / (2 * rmse),
        "mean_se": np.mean(standard_errors[valid_se])
        if valid_se.any()
        else np.nan,
        "coverage": coverage,
        "mcse_coverage": np.sqrt(coverage * (1 - coverage) / valid_se.sum())
        if valid_se.any()
        else np.nan,
        "ci_length": 2 * Z95 * np.mean(standard_errors[valid_se])
        if valid_se.any()
        else np.nan,
    }


def performance(
    df: pd.DataFrame, by: list[str], target: str = "target"
) -> pd.DataFrame:
    """Bias, empirical SE, RMSE, coverage and their Monte Carlo SEs by
    group.
    """
    rows = []
    for key, g in df.groupby(by, sort=False):
        key = key if isinstance(key, tuple) else (key,)
        m = _metrics(
            (g["estimate"] - g[target]).to_numpy(), g["se"].to_numpy()
        )
        rows.append({**dict(zip(by, key)), **m})
    return pd.DataFrame(rows)


def _paired_errors(df, sel_a: dict, sel_b: dict, target="target"):
    def pick(sel):
        g = df
        for k, v in sel.items():
            g = g[g[k] == v]
        return g.set_index("rep")[["estimate", target]]

    a, b = pick(sel_a), pick(sel_b)
    # Join on replication ID before comparing the two estimators.
    j = a.add_suffix("_a").join(b.add_suffix("_b"), how="inner")
    ea = (j["estimate_a"] - j[f"{target}_a"]).to_numpy()
    eb = (j["estimate_b"] - j[f"{target}_b"]).to_numpy()
    ok = np.isfinite(ea) & np.isfinite(eb)
    return ea[ok], eb[ok]


def paired_rmse_comparison(
    df: pd.DataFrame,
    sel_a: dict,
    sel_b: dict,
    n_boot: int = 2000,
    seed: int = 0,
    target: str = "target",
) -> dict:
    """RMSE difference (a - b) and ratio (a / b) on common replications.

    Uncertainty from a nonparametric bootstrap over replications, which
    keeps the pairing (both errors of a replication are resampled
    together).
    """
    ea, eb = _paired_errors(df, sel_a, sel_b, target)
    R = len(ea)
    rm_a, rm_b = np.sqrt(np.mean(ea**2)), np.sqrt(np.mean(eb**2))
    rng = np.random.default_rng(seed)
    # Resample the same replication indices for both estimates.
    idx = rng.integers(0, R, (n_boot, R))
    ba = np.sqrt(np.mean(ea[idx] ** 2, axis=1))
    bb = np.sqrt(np.mean(eb[idx] ** 2, axis=1))
    diff = ba - bb
    with np.errstate(divide="ignore", invalid="ignore"):
        ratio = ba / bb
    return {
        "n": R,
        "rmse_a": rm_a,
        "rmse_b": rm_b,
        "diff": rm_a - rm_b,
        "diff_se": diff.std(ddof=1),
        "diff_lo": np.quantile(diff, 0.025),
        "diff_hi": np.quantile(diff, 0.975),
        "ratio": rm_a / rm_b,
        "ratio_se": ratio.std(ddof=1),
        "ratio_lo": np.quantile(ratio, 0.025),
        "ratio_hi": np.quantile(ratio, 0.975),
        "corr_errors": float(np.corrcoef(ea, eb)[0, 1]),
    }
