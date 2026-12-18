"""Estimator validation; writes results/validation/validation.json.

1. SDID, SC and DID on California Proposition 99 versus Arkhangelsky et
   al. (2021).
2. Traditional DRDID versus the independent Python port of R DRDID
   (``drdid``).
3. Improved DRDID: IPT balancing, identities, and Monte Carlo coverage.
4. SDID solver sensitivity: default synthdid settings versus a 10x
   larger iteration cap and 1000x smaller stopping tolerance, on
   simulated panels.
5. Aggregation invariance of the fixed-window estimators and
   effect-profile identity, on simulated panels.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from temporal_did.aggregation import standard_resolutions  # noqa: E402
from temporal_did.dgp import simulate_panel  # noqa: E402
from temporal_did.estimators import (
    _with_intercept,
    drdid_imp,
    drdid_trad,  # noqa: E402
    ipt_pscore,
    residualize_on_covariates,
    sdid,
)
from temporal_did.scenarios import PRINCIPAL  # noqa: E402
from temporal_did.simulation import replicate_main  # noqa: E402

OUT = ROOT / "results" / "validation"


def prop99() -> dict:
    df = pd.read_csv(ROOT / "data" / "california_prop99.csv", sep=";")
    Y = df.pivot(index="State", columns="Year", values="PacksPerCapita")
    tr = Y.index == "California"
    T0 = int((Y.columns < 1989).sum())
    published = {"sdid": -15.6, "sc": -19.6, "did": -27.3}
    synthdid_r = {"sdid": -15.60383, "sc": -19.61966, "did": -27.34911}
    out = {}
    for m in published:
        r = sdid(Y.values, tr, T0, method=m)
        out[m] = {
            "estimate": r.estimate,
            "published_AER_table1": published[m],
            "synthdid_R": synthdid_r[m],
            "abs_diff_R": abs(r.estimate - synthdid_r[m]),
            **{k: v for k, v in r.info.items() if "hit" in k or "iter" in k},
        }
    return out


def drdid_checks(rng: np.random.Generator) -> dict:
    out = {}
    try:
        from drdid.drdid import drdid_panel

        diffs, se_diffs = [], []
        for _ in range(50):
            n = 500
            X = rng.normal(size=(n, 3))
            D = rng.random(n) < 1 / (
                1 + np.exp(-(0.4 * X[:, 0] - 0.6 * X[:, 2]))
            )
            y0 = X @ [1, 2, 3] + rng.normal(size=n)
            y1 = y0 + X @ [0.5, 0.2, 0.1] + D + rng.normal(size=n)
            r = drdid_trad(y1 - y0, D, X)
            att, inf = drdid_panel(y1, y0, D.astype(float), X)
            diffs.append(abs(r.estimate - att))
            se_diffs.append(abs(r.se - np.std(inf, ddof=1) / np.sqrt(n)))
        out["traditional_vs_drdid_python_port"] = {
            "max_abs_diff_att": max(diffs),
            "max_abs_diff_se": max(se_diffs),
        }
    except ImportError:
        out["traditional_vs_drdid_python_port"] = "package drdid not installed"
    # Monte Carlo: linear OR, logit PS, ATT = 1
    err, cov, bal = [], [], []
    for _ in range(1000):
        n = 1000
        X = rng.normal(size=(n, 2))
        D = rng.random(n) < 1 / (
            1 + np.exp(-(-1.0 + 0.8 * X[:, 0] - 0.5 * X[:, 1]))
        )
        dy = 0.5 + X @ [1.0, -1.0] + 1.0 * D + rng.normal(size=n)
        Z = _with_intercept(X, n)
        ps = ipt_pscore(D, Z)
        odds = ps[0] / (1 - ps[0])
        bal.append(np.abs(Z[D].sum(0) - (odds[~D, None] * Z[~D]).sum(0)).max())
        r = drdid_imp(dy, D, X, ps)
        err.append(r.estimate - 1.0)
        cov.append(abs(r.estimate - 1.0) <= 1.96 * r.se)
    out["improved_mc"] = {
        "reps": 1000,
        "n": 1000,
        "bias": float(np.mean(err)),
        "mcse_bias": float(np.std(err) / np.sqrt(1000)),
        "coverage": float(np.mean(cov)),
        "max_ipt_balance_error": float(max(bal)),
    }
    return out


def solver_sensitivity(reps: int = 40) -> pd.DataFrame:
    rows = []
    res = standard_resolutions(60, 36)
    for key in ("A0", "A", "D"):
        p = PRINCIPAL[key].params
        for s in range(reps):
            d = simulate_panel(p, np.random.default_rng(50_000 + s))
            for rn, r in res.items():
                Yr = residualize_on_covariates(r.aggregate(d.Y), d.X, d.D)
                a = sdid(Yr, d.D, r.T0)
                b = sdid(
                    Yr, d.D, r.T0, max_iter=100_000, min_decrease_factor=1e-8
                )
                rows.append(
                    {
                        "scenario": key,
                        "rep": s,
                        "resolution": rn,
                        "default": a.estimate,
                        "strict": b.estimate,
                        "abs_diff": abs(a.estimate - b.estimate),
                        "default_hit_max": a.info["omega_hit_max"]
                        or a.info["lambda_hit_max"],
                        "strict_hit_max": b.info["omega_hit_max"]
                        or b.info["lambda_hit_max"],
                    }
                )
    return pd.DataFrame(rows)


def invariance_checks(reps: int = 100) -> dict:
    p = PRINCIPAL["B"].params
    worst = {e: 0.0 for e in ("DRDID-A", "DRDID-H", "DID", "DID-noX")}
    profile_gap = 0.0
    shift = (-(6.5 + 24) / 36) - (-1.0)
    for s in range(reps):
        seed = np.random.SeedSequence(70_000 + s)
        a = pd.DataFrame(replicate_main(p, seed, s)[0]).set_index(
            ["resolution", "estimator"]
        )
        for e in worst:
            v = a.xs(e, level="estimator")["estimate"]
            worst[e] = max(worst[e], float(v.max() - v.min()))
        if s < 20:
            g = pd.DataFrame(
                replicate_main(
                    p.with_(effect_profile="gradual"),
                    np.random.SeedSequence(70_000 + s),
                    s,
                )[0]
            )
            g = g.set_index(["resolution", "estimator"])
            profile_gap = max(
                profile_gap,
                float(np.abs(g["estimate"] - a["estimate"] - shift).max()),
            )
    return {
        "max_range_across_resolutions": worst,
        "max_abs_dev_effect_profile_identity": profile_gap,
    }


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(2026)
    out = {
        "prop99": prop99(),
        "drdid": drdid_checks(rng),
        "invariance": invariance_checks(),
    }
    sens = solver_sensitivity()
    sens.to_csv(OUT / "sdid_solver_sensitivity.csv", index=False)
    out["sdid_solver_sensitivity"] = (
        sens.groupby(["scenario", "resolution"])
        .agg(
            max_abs_diff=("abs_diff", "max"),
            mean_abs_diff=("abs_diff", "mean"),
            share_default_hit_max=("default_hit_max", "mean"),
            share_strict_hit_max=("strict_hit_max", "mean"),
        )
        .reset_index()
        .to_dict(orient="records")
    )
    (OUT / "validation.json").write_text(
        json.dumps(out, indent=1, default=float)
    )
    print(json.dumps(out, indent=1, default=float))


if __name__ == "__main__":
    main()
