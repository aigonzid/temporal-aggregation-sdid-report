from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy.optimize import minimize

from temporal_did.aggregation import standard_resolutions
from temporal_did.dgp import DGPParams, simulate_panel
from temporal_did.estimators import (
    _sc_weight_fw,
    _with_intercept,
    drdid_imp,
    drdid_trad,
    ipt_pscore,
    sdid,
    sdid_jackknife_se,
)
from temporal_did.evaluation import paired_rmse_comparison, performance
from temporal_did.simulation import replicate_main

DATA = Path(__file__).resolve().parents[1] / "data" / "california_prop99.csv"


@pytest.fixture(scope="module")
def prop99():
    df = pd.read_csv(DATA, sep=";")
    Y = df.pivot(index="State", columns="Year", values="PacksPerCapita")
    return Y.values, (Y.index == "California"), int((Y.columns < 1989).sum())


@pytest.mark.parametrize(
    "method,expected",
    [("sdid", -15.6038), ("sc", -19.6197), ("did", -27.3491)],
)
def test_prop99_published_estimates(prop99, method, expected):
    # Arkhangelsky et al. (2021), Table 1: -15.6, -19.6, -27.3; synthdid
    # gives -15.60383, -19.61966, -27.34911.
    Y, tr, T0 = prop99
    assert sdid(Y, tr, T0, method=method).estimate == pytest.approx(
        expected, abs=5e-4
    )


def test_regularisation_follows_definition(prop99):
    Y, tr, T0 = prop99
    r = sdid(Y, tr, T0)
    sigma = np.std(np.diff(Y[~tr, :T0], axis=1), ddof=1)
    N1, T1 = tr.sum(), Y.shape[1] - T0
    assert r.noise_level == pytest.approx(sigma)
    assert r.zeta_omega == pytest.approx((N1 * T1) ** 0.25 * sigma)
    assert r.zeta_lambda == pytest.approx(1e-6 * sigma)
    assert r.omega.sum() == pytest.approx(1) and r.lam.sum() == pytest.approx(
        1
    )
    assert (r.omega >= 0).all() and (r.lam >= 0).all()


def test_frank_wolfe_reaches_qp_optimum():
    rng = np.random.default_rng(5)
    Y = rng.normal(size=(30, 9))
    zeta = 0.7
    lam, _, _ = _sc_weight_fw(Y, zeta, True, np.full(8, 1 / 8), 1e-12, 100000)
    Yc = Y - Y.mean(axis=0)
    A, b = Yc[:, :8], Yc[:, 8]

    def f(x):
        return zeta**2 * x @ x + np.sum((A @ x - b) ** 2) / 30

    qp = minimize(
        f,
        np.full(8, 1 / 8),
        method="SLSQP",
        bounds=[(0, 1)] * 8,
        constraints={"type": "eq", "fun": lambda x: x.sum() - 1},
        options={"ftol": 1e-14, "maxiter": 1000},
    )
    # Frank-Wolfe without away steps converges sublinearly (as in
    # synthdid)
    assert f(lam) <= qp.fun * (1 + 1e-4)


def test_jackknife_matches_brute_force():
    d = simulate_panel(DGPParams(n_units=40), np.random.default_rng(2))
    Ya = standard_resolutions(60, 36)["Y"].aggregate(d.Y)
    r = sdid(Ya, d.D, 5)
    se = sdid_jackknife_se(r)
    Y, N0 = r.Y, r.N0
    est = []
    for i in range(Y.shape[0]):
        keep = np.delete(np.arange(Y.shape[0]), i)
        om = r.omega if i >= N0 else np.delete(r.omega, i)
        om = om / om.sum()
        n0 = N0 - (i < N0)
        wu = np.concatenate(
            [-om, np.full(len(keep) - n0, 1 / (len(keep) - n0))]
        )
        wt = np.concatenate([-r.lam, np.full(3, 1 / 3)])
        est.append(wu @ Y[keep] @ wt)
    est = np.array(est)
    n = len(est)
    assert se == pytest.approx(
        np.sqrt((n - 1) / n * ((est - est.mean()) ** 2).sum())
    )


def test_drdid_traditional_matches_independent_implementation():
    drdid = pytest.importorskip("drdid.drdid")
    rng = np.random.default_rng(1)
    n = 800
    X = rng.normal(size=(n, 3))
    D = rng.random(n) < 1 / (1 + np.exp(-(0.3 * X[:, 0] - 0.5 * X[:, 1])))
    y0 = X @ [1, 2, 3] + rng.normal(size=n)
    y1 = y0 + X @ [0.5, 0.2, 0.1] + D + rng.normal(size=n)
    r = drdid_trad(y1 - y0, D, X)
    att, inf = drdid.drdid_panel(y1, y0, D.astype(float), X)
    assert r.estimate == pytest.approx(att, abs=1e-9)
    np.testing.assert_allclose(r.influence, inf, atol=1e-8)


def test_drdid_improved_properties():
    rng = np.random.default_rng(4)
    n = 600
    X = rng.normal(size=(n, 2))
    D = rng.random(n) < 1 / (1 + np.exp(-(-1 + X[:, 0])))
    dy = X @ [1.0, -0.5] + 0.7 * D + rng.normal(size=n)
    Z = _with_intercept(X, n)
    ps, g, conv = ipt_pscore(D, Z)
    assert conv
    odds = ps / (1 - ps)
    # IPT: odds-weighted controls reproduce the treated covariate sums
    np.testing.assert_allclose(
        Z[D].sum(0), (odds[~D, None] * Z[~D]).sum(0), atol=1e-8
    )
    r = drdid_imp(dy, D, X)
    # with a linear OR on the same covariates the estimator equals
    # IPT-weighted IPW
    ipw = dy[D].mean() - np.average(dy[~D], weights=odds[~D])
    assert r.estimate == pytest.approx(
        ipw, abs=1e-7
    )  # exact up to the IPT tolerance
    # without covariates it is the simple difference in mean changes
    r0 = drdid_imp(dy, D, None)
    assert r0.estimate == pytest.approx(
        dy[D].mean() - dy[~D].mean(), abs=1e-12
    )


def _main_rows(params, seed):
    rows, _ = replicate_main(params, np.random.SeedSequence(seed), 0)
    return pd.DataFrame(rows).set_index(["resolution", "estimator"])[
        "estimate"
    ]


def test_fixed_window_estimators_invariant_to_aggregation():
    est = _main_rows(DGPParams(), 123)
    for e in ("DRDID-A", "DRDID-H", "DID", "DID-noX"):
        vals = est.xs(e, level="estimator")
        assert vals.max() - vals.min() < 1e-10, e
    # last-period baseline coincides with the fixed window at the yearly
    # resolution
    assert est[("Y", "DRDID-B")] == pytest.approx(
        est[("Y", "DRDID-A")], abs=1e-12
    )
    assert abs(est[("M", "DRDID-B")] - est[("M", "DRDID-A")]) > 1e-6


def test_effect_profile_shifts_estimates_by_estimand_only():
    p = DGPParams()
    g = p.with_(effect_profile="gradual")
    a, b = _main_rows(p, 77), _main_rows(g, 77)
    shift = (-(6.5 + 24) / 36) - (-1.0)
    np.testing.assert_allclose((b - a).to_numpy(), shift, atol=1e-8)


def test_performance_metrics():
    df = pd.DataFrame(
        {
            "rep": range(4),
            "estimate": [1.0, 2.0, 3.0, 6.0],
            "target": 2.0,
            "se": [1.0, 1.0, 1.0, 1.0],
            "g": "x",
        }
    )
    m = performance(df, ["g"]).iloc[0]
    err = np.array([-1, 0, 1, 4.0])
    assert m.bias == pytest.approx(err.mean())
    assert m.rmse == pytest.approx(np.sqrt(np.mean(err**2)))
    assert m.emp_se == pytest.approx(err.std(ddof=1))
    assert m.coverage == pytest.approx(0.75)
    df2 = pd.concat(
        [df.assign(g="a"), df.assign(g="b", estimate=df.estimate * 2 - 2)]
    )
    c = paired_rmse_comparison(df2, {"g": "a"}, {"g": "b"}, n_boot=200)
    assert c["ratio"] == pytest.approx(0.5)
