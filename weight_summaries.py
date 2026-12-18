"""Summaries of the time-weight diagnostics in results/weights/.

The summary tables for the final paper are written to
results/weights_summary/.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

from .evaluation import paired_rmse_comparison, performance

RES = ("M", "Q", "Y")
WEIGHT_COLS = (
    "train_mse_cf",
    "valid_mse_cf",
    "risk_hat",
    "risk_star",
    "risk_uniform",
    "ess_month_hat",
    "ess_month_star",
    "ess_unit",
    "dist_star",
    "treated_cf_err",
)


def load(wdir: Path, cond: str) -> dict:
    rows = pd.read_csv(wdir / f"{cond}_rows.csv.gz")
    diag = pd.read_csv(wdir / f"{cond}_diag.csv.gz")
    lam = dict(np.load(wdir / f"{cond}_lambda.npz"))
    fp = wdir / f"{cond}_failures.csv"
    nfail = (
        len(pd.read_csv(fp)) if fp.exists() and fp.read_text().strip() else 0
    )
    return {"rows": rows, "diag": diag, "lam": lam, "n_fail": nfail}


def conditions(wdir: Path) -> list[str]:
    return sorted(
        p.name[: -len("_rows.csv.gz")] for p in wdir.glob("*_rows.csv.gz")
    )


def _mean_se(x: pd.Series) -> tuple[float, float]:
    x = x.dropna()
    return float(x.mean()), float(x.std(ddof=1) / np.sqrt(len(x)))


def weight_table(d: dict, cond: str) -> pd.DataFrame:
    """Training, held-out and population prediction error of the time
    weights.
    """
    lam = d["lam"]
    out = []
    for r in RES:
        g = d["diag"][d["diag"].resolution == r]
        row = {
            "condition": cond,
            "resolution": r,
            "n": len(g),
            "T0": int(g.T0.iloc[0]),
        }
        for c in WEIGHT_COLS:
            row[c], row[f"mcse_{c}"] = _mean_se(g[c])
        row["gap"], row["mcse_gap"] = _mean_se(g.valid_mse_cf - g.train_mse_cf)
        row["excess_risk"], row["mcse_excess_risk"] = _mean_se(
            g.risk_hat - g.risk_star
        )
        row["frac_risk_above_uniform"] = float(
            (g.risk_hat > g.risk_uniform).mean()
        )
        h, s = lam[f"{r}_hat"], lam[f"{r}_star"]
        row["max_weight_hat"] = float(h.max(axis=1).mean())
        row["max_weight_star"] = float(s.max(axis=1).mean())
        # instability: across-replication sd of the estimated weight
        # around the replication's own population weight, averaged over
        # months
        row["sd_dev_star"] = float((h - s).std(axis=0, ddof=1).mean())
        row["l1_dev_star"] = float(np.abs(h - s).sum(axis=1).mean())
        out.append(row)
    # Append the cross-validated monthly estimator as its own resolution
    # label.
    g = d["diag"][d["diag"].resolution == "M"]
    h, s = lam["M_reg"], lam["M_star"]
    reg = {
        "condition": cond,
        "resolution": "M-reg",
        "n": len(g),
        "T0": int(g.T0.iloc[0]),
        "ess_month_hat": g.ess_month_reg.mean(),
        "risk_hat": g.risk_reg.mean(),
        "mcse_risk_hat": g.risk_reg.std(ddof=1) / np.sqrt(len(g)),
        "risk_star": g.risk_star.mean(),
        "risk_uniform": g.risk_uniform.mean(),
        "excess_risk": (g.risk_reg - g.risk_star).mean(),
        "mcse_excess_risk": (g.risk_reg - g.risk_star).std(ddof=1)
        / np.sqrt(len(g)),
        "frac_risk_above_uniform": float((g.risk_reg > g.risk_uniform).mean()),
        "max_weight_hat": float(h.max(axis=1).mean()),
        "sd_dev_star": float((h - s).std(axis=0, ddof=1).mean()),
        "l1_dev_star": float(np.abs(h - s).sum(axis=1).mean()),
    }
    out.append(reg)
    return pd.DataFrame(out)


def ridge_path(d: dict, etas: list[float], cond: str) -> pd.DataFrame:
    g = d["diag"][d["diag"].resolution == "M"]
    rows = d["rows"]
    out = []
    for j, eta in enumerate(etas):
        e = rows[rows.estimator == f"SDID-eta{j}"]
        err = e.estimate - e.target
        out.append(
            {
                "condition": cond,
                "eta": eta,
                "valid_mse": g[f"valid_mse_eta{j}"].mean(),
                "train_mse": g[f"train_mse_eta{j}"].mean(),
                "risk": g[f"risk_eta{j}"].mean(),
                "ess": g[f"ess_eta{j}"].mean(),
                "att_rmse": float(np.sqrt(np.mean(err**2))),
                "share_selected": float(
                    (np.isclose(g.eta_selected, eta)).mean()
                ),
            }
        )
    return pd.DataFrame(out)


ATT_ESTIMATORS = (
    "SDID",
    "SDID-reg",
    "SDID-oracle-lambda",
    "SDID-time",
    "SDID-unit",
    "DRDID-A",
    "DID",
)


def att_table(d: dict, cond: str) -> pd.DataFrame:
    rows = d["rows"][d["rows"].estimator.isin(ATT_ESTIMATORS)]
    p = performance(rows, ["estimator", "resolution"])
    p.insert(0, "condition", cond)
    return p


def contrasts(d: dict, cond: str, n_boot: int = 2000) -> pd.DataFrame:
    """Paired RMSE ratios with bootstrap intervals over replications."""
    rows = d["rows"]

    def S(est, res):
        return {"estimator": est, "resolution": res}

    pairs = {
        "SDID M / SDID Q": (S("SDID", "M"), S("SDID", "Q")),
        "SDID M / SDID Y": (S("SDID", "M"), S("SDID", "Y")),
        "SDID Q / SDID Y": (S("SDID", "Q"), S("SDID", "Y")),
        "SDID-reg M / SDID M": (S("SDID-reg", "M"), S("SDID", "M")),
        "SDID-reg M / SDID Q": (S("SDID-reg", "M"), S("SDID", "Q")),
        "SDID-reg M / SDID Y": (S("SDID-reg", "M"), S("SDID", "Y")),
        "oracle-lambda M / SDID M": (
            S("SDID-oracle-lambda", "M"),
            S("SDID", "M"),
        ),
        "oracle-lambda M / oracle-lambda Y": (
            S("SDID-oracle-lambda", "M"),
            S("SDID-oracle-lambda", "Y"),
        ),
        "omegaM-lambdaY / SDID M": (S("omegaM-lambdaY", "M"), S("SDID", "M")),
        "omegaY-lambdaM / SDID Y": (S("omegaY-lambdaM", "M"), S("SDID", "Y")),
        "SDID-unit M / DID": (S("SDID-unit", "M"), S("DID", "M")),
        "SDID M / DID": (S("SDID", "M"), S("DID", "M")),
        "SDID M / DRDID-A": (S("SDID", "M"), S("DRDID-A", "M")),
    }
    out = []
    for k, (a, b) in pairs.items():
        c = paired_rmse_comparison(rows, a, b, n_boot=n_boot)
        out.append({"condition": cond, "contrast": k, **c})
    return pd.DataFrame(out)


def decomposition(d: dict, cond: str) -> pd.DataFrame:
    """3x3 RMSE grid: unit weights from resolution a, time weights from
    b.
    """
    rows = d["rows"]
    out = []
    for a in RES:
        for b in RES:
            e = rows[rows.estimator == f"omega{a}-lambda{b}"]
            err = e.estimate - e.target
            out.append(
                {
                    "condition": cond,
                    "omega": a,
                    "lambda": b,
                    "rmse": float(np.sqrt(np.mean(err**2))),
                    "bias": float(err.mean()),
                }
            )
    return pd.DataFrame(out)


def association(d: dict, cond: str) -> pd.DataFrame:
    """Does held-out time-weight error track ATT error across
    replications?

    Level: Spearman correlation between held-out MSE and squared ATT
    error at each resolution. Within replication: correlation between
    the M-minus-Y difference in held-out MSE and the M-minus-Y
    difference in squared error, and the share of replications in which
    the resolution with the lower held-out MSE also has the lower
    absolute error.
    """
    rows = d["rows"][d["rows"].estimator == "SDID"].copy()
    rows["sq"] = (rows.estimate - rows.target) ** 2
    j = d["diag"].merge(
        rows[["rep", "resolution", "sq"]], on=["rep", "resolution"]
    )
    out = []
    for r in RES:
        g = j[j.resolution == r]
        for c in ("valid_mse_cf", "risk_hat"):
            rho, p = stats.spearmanr(g[c], g.sq)
            out.append(
                {
                    "condition": cond,
                    "kind": f"level {r}",
                    "x": c,
                    "rho": rho,
                    "p": p,
                    "n": len(g),
                }
            )
        rho, p = stats.spearmanr(g.treated_cf_err**2, g.sq)
        out.append(
            {
                "condition": cond,
                "kind": f"level {r}",
                "x": "treated_cf_err^2",
                "rho": rho,
                "p": p,
                "n": len(g),
            }
        )
    w = j.pivot(
        index="rep",
        columns="resolution",
        values=["valid_mse_cf", "risk_hat", "sq"],
    )
    for other in ("Q", "Y"):
        dv = w["valid_mse_cf"]["M"] - w["valid_mse_cf"][other]
        dr = w["risk_hat"]["M"] - w["risk_hat"][other]
        ds = w["sq"]["M"] - w["sq"][other]
        for nm, x in (("valid_mse_cf", dv), ("risk_hat", dr)):
            rho, p = stats.spearmanr(x, ds)
            agree = float(((x < 0) == (ds < 0)).mean())
            out.append(
                {
                    "condition": cond,
                    "kind": f"diff M-{other}",
                    "x": nm,
                    "rho": rho,
                    "p": p,
                    "n": len(ds),
                    "sign_agreement": agree,
                }
            )
    return pd.DataFrame(out)


def bootstrap_table(wdir: Path) -> pd.DataFrame:
    out = []
    for p in sorted(wdir.glob("boot_*.csv.gz")):
        b = pd.read_csv(p)
        cond = p.name[len("boot_") : -len(".csv.gz")]
        for r, g in b.groupby("resolution"):
            for m in ("jackknife", "bootstrap"):
                q = performance(
                    g.assign(se=g[f"se_{m}"]), ["resolution"]
                ).iloc[0]
                out.append(
                    {
                        "condition": cond,
                        "resolution": r,
                        "method": m,
                        "n": int(q.n),
                        "rmse": q.rmse,
                        "emp_se": q.emp_se,
                        "mean_se": q.mean_se,
                        "coverage": q.coverage,
                        "mcse_coverage": q.mcse_coverage,
                        "ci_length": q.ci_length,
                    }
                )
    return pd.DataFrame(out)


def summarize(wdir: Path, out_dir: Path) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    meta = json.loads((wdir / "metadata.json").read_text())
    etas = meta["etas"]
    tabs = {
        k: []
        for k in (
            "weights",
            "ridge",
            "att",
            "contrasts",
            "decomposition",
            "association",
        )
    }
    fails = {}
    for c in conditions(wdir):
        d = load(wdir, c)
        fails[c] = d["n_fail"]
        tabs["weights"].append(weight_table(d, c))
        tabs["ridge"].append(ridge_path(d, etas, c))
        tabs["att"].append(att_table(d, c))
        tabs["contrasts"].append(contrasts(d, c))
        tabs["decomposition"].append(decomposition(d, c))
        tabs["association"].append(association(d, c))
    res = {k: pd.concat(v, ignore_index=True) for k, v in tabs.items()}
    res["bootstrap"] = bootstrap_table(wdir)
    res["failures"] = (
        pd.Series(fails, name="n_failed")
        .rename_axis("condition")
        .reset_index()
    )
    for k, v in res.items():
        v.to_csv(out_dir / f"{k}.csv", index=False)
    return res
