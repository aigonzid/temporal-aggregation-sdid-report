"""Figures for the paper and the methodological notebook (matplotlib,
print-oriented).

Colour follows the estimator family in a fixed order (validated default
palette, slots 1-3): SDID blue, DRDID orange, fixed-window benchmarks
aqua. Resolution is encoded by marker shape, so identity never relies on
colour alone.
"""

from __future__ import annotations

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

BLUE, ORANGE, AQUA = "#2a78d6", "#eb6834", "#1baf7a"
INK, MUTED, GRID = "#0b0b0b", "#52514e", "#e4e3df"
MARKER = {"M": "o", "Q": "s", "Y": "^"}
RES_NAME = {"M": "monthly", "Q": "quarterly", "Y": "yearly"}
SCEN_LABEL = {
    "A0": "A0\n0.98",
    "A": "A\n0.90",
    "C": "C\n0.30",
    "B0": "B0\n0.98",
    "B": "B\n0.90",
    "D": "D\n0.30",
}


def setup():
    mpl.rcParams.update(
        {
            "font.family": "serif",
            "font.size": 8,
            "axes.titlesize": 8.5,
            "axes.labelsize": 8,
            "xtick.labelsize": 7,
            "ytick.labelsize": 7,
            "legend.fontsize": 7,
            "axes.edgecolor": MUTED,
            "axes.linewidth": 0.6,
            "xtick.color": MUTED,
            "ytick.color": MUTED,
            "axes.labelcolor": INK,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "axes.grid.axis": "y",
            "grid.color": GRID,
            "grid.linewidth": 0.6,
            "figure.dpi": 150,
            "savefig.bbox": "tight",
            "savefig.dpi": 300,
            "lines.linewidth": 1.2,
        }
    )


def _scenario_axis(ax, order):
    ax.set_xticks(range(len(order)))
    ax.set_xticklabels([SCEN_LABEL[s] for s in order])
    split = len(order) / 2 - 0.5
    ax.axvline(split, color=MUTED, lw=0.6, ls=(0, (2, 2)))
    ax.set_xlabel(
        r"scenario and $\rho_u$ (left: low noise, right: high noise)"
    )


def fig_rmse(perf: pd.DataFrame, order, ax=None):
    """RMSE by scenario: SDID and DRDID-B at three resolutions plus
    fixed windows.
    """
    ax = ax or plt.gca()
    x = np.arange(len(order))
    spec = [("SDID", BLUE, -0.21), ("DRDID-B", ORANGE, 0.0)]
    for est, col, dx in spec:
        for k, r in enumerate(("M", "Q", "Y")):
            v = [
                perf.query(
                    "scenario==@s and estimator==@est and resolution==@r"
                ).rmse.item()
                for s in order
            ]
            ax.plot(
                x + dx + (k - 1) * 0.06,
                v,
                MARKER[r],
                color=col,
                ms=4.5,
                mfc="white" if r == "Q" else col,
                mew=1,
                label=f"{est}, {RES_NAME[r]}",
            )
    for est, ls in (("DRDID-H", "-"), ("DID", ":")):
        v = [
            perf.query(
                "scenario==@s and estimator==@est and resolution=='M'"
            ).rmse.item()
            for s in order
        ]
        ax.plot(
            x + 0.21,
            v,
            "D" if est == "DRDID-H" else "x",
            color=AQUA,
            ms=4,
            mew=1,
            label={"DRDID-H": "DRDID-H", "DID": "DID (all pre-periods)"}[est],
        )
    ax.set_ylabel("RMSE")
    ax.set_ylim(0, None)
    _scenario_axis(ax, order)
    return ax


def fig_contrasts(
    con: pd.DataFrame,
    order,
    estimators=("SDID", "DRDID-B"),
    ax=None,
    contrast="M-Y",
):
    """Paired RMSE difference (finer minus yearly) with 95% bootstrap
    intervals.
    """
    ax = ax or plt.gca()
    x = np.arange(len(order))
    cols = {
        "SDID": BLUE,
        "DRDID-B": ORANGE,
        "SDID-time": BLUE,
        "SDID-unit": BLUE,
    }
    for j, est in enumerate(estimators):
        d = (
            con.query("estimator==@est and contrast==@contrast")
            .set_index("scenario")
            .loc[order]
        )
        dx = (j - (len(estimators) - 1) / 2) * 0.18
        ax.errorbar(
            x + dx,
            d["diff"],
            yerr=[d["diff"] - d["diff_lo"], d["diff_hi"] - d["diff"]],
            fmt="o",
            color=cols.get(est, MUTED),
            ms=4,
            elinewidth=1,
            capsize=0,
            label=est,
        )
    ax.axhline(0, color=MUTED, lw=0.8)
    ax.set_ylabel(f"RMSE({contrast.split('-')[0]}) $-$ RMSE(Y)")
    _scenario_axis(ax, order)
    return ax


# --------------------------------------------------------------------
# Time-weight diagnostics (results/weights_summary)
# --------------------------------------------------------------------


def fig_weight_error(w: pd.DataFrame, att: pd.DataFrame, conds, titles, axes):
    """Row 1: prediction error of the time weights by resolution
    (training and held-out MSE over control units, population risk of
    the estimated and of the population-optimal weights). Row 2: ATT
    RMSE of SDID with estimated, cross-validated ridge (monthly) and
    population-optimal time weights.
    """
    xs = np.arange(3)
    for j, c in enumerate(conds):
        ax = axes[0, j]
        g = (
            w[(w.condition == c) & w.resolution.isin(list("MQY"))]
            .set_index("resolution")
            .loc[list("MQY")]
        )
        spec = [
            (
                "train_mse_cf",
                MUTED,
                "o",
                (0, (3, 2)),
                "training MSE (controls)",
            ),
            ("valid_mse_cf", BLUE, "o", "-", "held-out MSE (controls)"),
            (
                "risk_hat",
                ORANGE,
                "s",
                "-",
                r"population risk, estimated $\hat\lambda$",
            ),
            (
                "risk_star",
                AQUA,
                "^",
                "-",
                r"population risk, optimal $\lambda^*$",
            ),
        ]
        for col, colr, mk, ls, lab in spec:
            ax.plot(xs, g[col], marker=mk, color=colr, ls=ls, ms=4, label=lab)
        r = w[(w.condition == c) & (w.resolution == "M-reg")].iloc[0]
        ax.plot(
            [0],
            [r.risk_hat],
            marker="D",
            color=ORANGE,
            mfc="white",
            ms=4.5,
            ls="none",
            label=r"population risk, monthly ridge (CV)",
        )
        ax.axhline(g.risk_uniform.iloc[0], color=MUTED, lw=0.7, ls=":")
        ax.set_title(titles[j])
        ax.set_xticks(xs, ["M", "Q", "Y"])
        if j == 0:
            ax.set_ylabel("MSE of predicted\npost-period mean")
        ax = axes[1, j]
        for est, colr, mk, lab in (
            ("SDID", BLUE, "o", "SDID, estimated weights"),
            (
                "SDID-oracle-lambda",
                AQUA,
                "^",
                r"SDID with $\lambda^*$ (infeasible)",
            ),
        ):
            v = [
                att.query(
                    "condition==@c and estimator==@est and resolution==@r"
                ).rmse.item()
                for r in "MQY"
            ]
            ax.plot(xs, v, marker=mk, color=colr, ms=4, label=lab)
        v = att.query("condition==@c and estimator=='SDID-reg'").rmse.item()
        ax.plot(
            [0],
            [v],
            marker="D",
            color=ORANGE,
            mfc="white",
            ms=4.5,
            ls="none",
            label="SDID, monthly ridge (CV)",
        )
        dd = att.query("condition==@c and estimator=='DID'").rmse.item()
        ax.axhline(dd, color=MUTED, lw=0.7, ls=":")
        ax.set_xticks(xs, ["M", "Q", "Y"])
        if j == 0:
            ax.set_ylabel("ATT RMSE")
    return axes


def fig_reg_ratios(con: pd.DataFrame, conds, labels, ax):
    """RMSE relative to yearly SDID, paired bootstrap 95% intervals."""
    spec = [
        ("SDID M / SDID Y", BLUE, "o", "monthly, default"),
        ("SDID-reg M / SDID Y", ORANGE, "D", "monthly, ridge (CV)"),
        ("SDID Q / SDID Y", AQUA, "s", "quarterly, default"),
    ]
    y = np.arange(len(conds))[::-1]
    for k, (name, colr, mk, lab) in enumerate(spec):
        d = con[con.contrast == name].set_index("condition").loc[conds]
        dy = (1 - k) * 0.22
        ax.errorbar(
            d.ratio,
            y + dy,
            xerr=[d.ratio - d.ratio_lo, d.ratio_hi - d.ratio],
            fmt=mk,
            color=colr,
            mfc="white" if mk == "D" else colr,
            ms=4,
            elinewidth=1,
            capsize=0,
            label=lab,
        )
    ax.axvline(1, color=MUTED, lw=0.8)
    ax.set_yticks(y, labels)
    ax.grid(axis="x", color=GRID, lw=0.6)
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("RMSE relative to yearly SDID")
    return ax
