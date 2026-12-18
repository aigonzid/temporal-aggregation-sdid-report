"""Summaries of the raw Monte Carlo output used by the notebooks and the
paper.

Everything reported in the manuscripts is computed here from the saved
raw estimates, so text, tables and figures cannot diverge from the
simulations.
"""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from .evaluation import paired_rmse_comparison, performance

MAIN_ORDER = ["A0", "A", "C", "B0", "B", "D"]
RES_ORDER = ["M", "Q", "Y"]
EST_LABEL = {
    "SDID": "SDID",
    "SDID-unit": "SDID (unit weights only)",
    "SDID-time": "SDID (time weights only)",
    "SDID-noX": "SDID, no covariates",
    "DID": "DID (all pre-periods)",
    "DID-noX": "DID, no covariates",
    "DRDID-A": "DRDID-A (fixed 12-month baseline)",
    "DRDID-B": "DRDID-B (last-period baseline)",
    "DRDID-H": "DRDID-H (A + history summaries)",
}


def load_raw(raw_dir: Path) -> dict:
    raw_dir = Path(raw_dir)
    meta = json.loads((raw_dir / "metadata.json").read_text())
    est, diag, fails = {}, {}, {}
    for key in meta["scenarios"]:
        est[key] = pd.read_csv(raw_dir / f"{key}_estimates.csv.gz")
        diag[key] = pd.read_csv(raw_dir / f"{key}_diagnostics.csv.gz")
        f = raw_dir / f"{key}_failures.csv"
        fails[key] = (
            pd.read_csv(f) if f.read_text().strip() else pd.DataFrame()
        )
    return {
        "meta": meta,
        "estimates": est,
        "diagnostics": diag,
        "failures": fails,
    }


def main_performance(raw: dict) -> pd.DataFrame:
    frames = []
    for key, df in raw["estimates"].items():
        if raw["meta"]["scenarios"][key]["kind"] != "main":
            continue
        p = performance(df, ["scenario", "resolution", "estimator"])
        frames.append(p)
    return pd.concat(frames, ignore_index=True)


def timing_performance(raw: dict) -> pd.DataFrame:
    frames = []
    for key, df in raw["estimates"].items():
        if raw["meta"]["scenarios"][key]["kind"] != "timing":
            continue
        a = performance(
            df,
            ["scenario", "profile", "resolution", "estimator"],
            target="target",
        )
        b = performance(
            df,
            ["scenario", "profile", "resolution", "estimator"],
            target="own_target",
        )
        b = b[
            [
                "scenario",
                "profile",
                "resolution",
                "estimator",
                "bias",
                "rmse",
                "coverage",
            ]
        ]
        b.columns = [*b.columns[:4], "bias_own", "rmse_own", "coverage_own"]
        extra = (
            df.groupby(["scenario", "profile", "resolution"])
            .agg(
                target=("target", "first"),
                own_target=("own_target", "first"),
                n_pre_months=("n_pre_months", "first"),
                post_start=("post_start", "first"),
            )
            .reset_index()
        )
        frames.append(a.merge(b).merge(extra))
    return pd.concat(frames, ignore_index=True)


def resolution_contrasts(
    raw: dict,
    estimators=("SDID", "DRDID-B", "SDID-time", "SDID-unit", "SDID-noX"),
    n_boot: int = 2000,
) -> pd.DataFrame:
    """Within-estimator RMSE differences between resolutions (finer
    minus yearly).
    """
    rows = []
    for key in MAIN_ORDER:
        if key not in raw["estimates"]:
            continue
        df = raw["estimates"][key]
        for e in estimators:
            for fine in ("M", "Q"):
                c = paired_rmse_comparison(
                    df,
                    {"estimator": e, "resolution": fine},
                    {"estimator": e, "resolution": "Y"},
                    n_boot=n_boot,
                )
                rows.append(
                    {
                        "scenario": key,
                        "estimator": e,
                        "contrast": f"{fine}-Y",
                        **c,
                    }
                )
    return pd.DataFrame(rows)


def estimator_ratios(raw: dict, n_boot: int = 2000) -> pd.DataFrame:
    """RMSE ratios between SDID at each resolution and the DRDID
    variants.
    """
    rows = []
    for key in MAIN_ORDER:
        if key not in raw["estimates"]:
            continue
        df = raw["estimates"][key]
        for a in RES_ORDER:
            for ref in ("DRDID-A", "DRDID-H", "DID"):
                c = paired_rmse_comparison(
                    df,
                    {"estimator": "SDID", "resolution": a},
                    {"estimator": ref, "resolution": "M"},
                    n_boot=n_boot,
                )
                rows.append(
                    {"scenario": key, "resolution": a, "reference": ref, **c}
                )
            c = paired_rmse_comparison(
                df,
                {"estimator": "SDID", "resolution": a},
                {"estimator": "DRDID-B", "resolution": a},
                n_boot=n_boot,
            )
            rows.append(
                {
                    "scenario": key,
                    "resolution": a,
                    "reference": "DRDID-B (same res.)",
                    **c,
                }
            )
    return pd.DataFrame(rows)


def sdid_weight_summary(raw: dict) -> pd.DataFrame:
    frames = []
    for key, d in raw["diagnostics"].items():
        if raw["meta"]["scenarios"][key]["kind"] != "main":
            continue
        g = (
            d.groupby("resolution")
            .agg(
                zeta_omega=("zeta_omega", "mean"),
                noise_level=("noise_level", "mean"),
                omega_eff_n=("omega_eff_n", "mean"),
                lambda_eff_n=("lambda_eff_n", "mean"),
                lambda_mean_lag=("lambda_mean_lag", "mean"),
                lambda_last12=("lambda_last12", "mean"),
                pre_fit_rmse=("pre_fit_rmse", "mean"),
                omega_hit_max=("omega_hit_max", "mean"),
                lambda_hit_max=("lambda_hit_max", "mean"),
            )
            .reset_index()
        )
        g.insert(0, "scenario", key)
        frames.append(g)
    return pd.concat(frames, ignore_index=True)


def summarize(raw_dir: Path, out_dir: Path) -> dict:
    raw = load_raw(raw_dir)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    tabs = {
        "main_performance": main_performance(raw),
        "timing_performance": timing_performance(raw),
        "resolution_contrasts": resolution_contrasts(raw),
        "estimator_ratios": estimator_ratios(raw),
        "sdid_weights": sdid_weight_summary(raw),
    }
    for k, v in tabs.items():
        v.to_csv(out_dir / f"{k}.csv", index=False)
    fails = {k: len(v) for k, v in raw["failures"].items()}
    (out_dir / "failures.json").write_text(json.dumps(fails, indent=1))
    return tabs


def fmt(x: float, d: int = 3) -> str:
    """Format a number with a true minus sign for LaTeX math."""
    s = f"{x:.{d}f}"
    return s.replace("-", "−")
