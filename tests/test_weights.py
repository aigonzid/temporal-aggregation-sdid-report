import numpy as np
import pytest

from temporal_did.aggregation import standard_resolutions
from temporal_did.dgp import DGPParams, draw_control_pool, simulate_panel
from temporal_did.estimators import residualize_on_covariates, sdid
from temporal_did.weights import (
    crossfit_time_weights,
    ess,
    expand_to_months,
    fit_time_weights,
    fold_fit,
    noise_level,
    population_time_weights,
    weighted_dd,
)
from temporal_did.weightsim import _folds, replicate_weights


@pytest.fixture(scope="module")
def panel():
    return simulate_panel(DGPParams(sd_nu=2.0), np.random.default_rng(3))


def test_default_fit_reproduces_sdid_time_weights(panel):
    r = standard_resolutions(60, 36)["M"]
    Yr = residualize_on_covariates(r.aggregate(panel.Y), panel.X, panel.D)
    s = sdid(Yr, panel.D, 60)
    A, b = Yr[~panel.D, :60], Yr[~panel.D, 60:].mean(axis=1)
    lam, _, _ = fit_time_weights(A, b, 1e-6, noise_level(A))
    np.testing.assert_allclose(lam, s.lam, atol=1e-12)
    assert weighted_dd(Yr, panel.D, 60, s.omega, s.lam) == pytest.approx(
        s.estimate, abs=1e-12
    )


def test_crossfit_has_no_leakage(panel):
    r = standard_resolutions(60, 36)["Q"]
    Ya = r.aggregate(panel.Y)
    ctrl = ~panel.D
    folds = _folds(int(ctrl.sum()), np.random.default_rng(0))
    base = crossfit_time_weights(Ya, panel.X, ctrl, r.T0, folds, (1e-6, 0.3))
    # treated units never enter
    Yt = Ya.copy()
    Yt[panel.D] += np.random.default_rng(1).normal(0, 5, Yt[panel.D].shape)
    same = crossfit_time_weights(Yt, panel.X, ctrl, r.T0, folds, (1e-6, 0.3))
    np.testing.assert_allclose(same["valid_mse"], base["valid_mse"])
    np.testing.assert_allclose(same["train_mse"], base["train_mse"])
    # held-out units' post-treatment outcomes do not affect the weights
    # fitted for them
    idx = np.flatnonzero(ctrl)
    tr, va = idx[folds != 0], idx[folds == 0]
    Yv = Ya.copy()
    Yv[va, r.T0 :] += 3.0
    f0 = fold_fit(Ya, panel.X, tr, va, r.T0, (1e-6,))[0]
    f1 = fold_fit(Yv, panel.X, tr, va, r.T0, (1e-6,))[0]
    np.testing.assert_allclose(f0[0], f1[0])
    assert f0[2] == f1[2]
    assert not np.allclose(f0[3], f1[3])


def test_block_constrained_monthly_equals_aggregated(panel):
    res = standard_resolutions(60, 36)
    YrM = residualize_on_covariates(
        res["M"].aggregate(panel.Y), panel.X, panel.D
    )
    YrY = residualize_on_covariates(
        res["Y"].aggregate(panel.Y), panel.X, panel.D
    )
    sY = sdid(YrY, panel.D, 5)
    lam_m = expand_to_months(sY.lam, np.full(5, 12))
    assert lam_m.sum() == pytest.approx(1.0)
    assert weighted_dd(YrM, panel.D, 60, sY.omega, lam_m) == pytest.approx(
        sY.estimate, abs=1e-12
    )


def test_ridge_shrinks_towards_uniform(panel):
    r = standard_resolutions(60, 36)["M"]
    Yr = residualize_on_covariates(r.aggregate(panel.Y), panel.X, panel.D)
    A, b = Yr[~panel.D, :60], Yr[~panel.D, 60:].mean(axis=1)
    e = [ess(fit_time_weights(A, b, eta)[0]) for eta in (1e-6, 0.3, 10.0)]
    assert e[0] < e[1] < e[2] and e[2] > 55


def test_population_weights_minimise_pool_risk(panel):
    p = DGPParams(sd_nu=2.0)
    pool, Xp = draw_control_pool(p, panel, np.random.default_rng(9), 3000)
    r = standard_resolutions(60, 36)["Y"]
    Pr = residualize_on_covariates(
        r.aggregate(pool), Xp, np.zeros(len(pool), bool)
    )
    A, b = Pr[:, :5], Pr[:, 5:].mean(axis=1)
    lam = population_time_weights(A, b)
    fw, _, _ = fit_time_weights(A, b, 1e-6, max_iter=200_000)
    risk = lambda w: np.var(b - A @ w)  # noqa: E731
    assert risk(lam) <= risk(fw) + 1e-6
    rng = np.random.default_rng(0)
    for _ in range(20):
        w = rng.dirichlet(np.ones(5))
        assert risk(lam) <= risk(w) + 1e-9


def test_pool_units_are_controls_and_share_common_series(panel):
    p = DGPParams(sd_nu=2.0)
    pool, Xp = draw_control_pool(p, panel, np.random.default_rng(4), 4000)
    big = simulate_panel(
        p.with_(n_units=20000, min_treated=10), np.random.default_rng(5)
    )
    assert abs(Xp[:, 0].mean() - big.X[~big.D, 0].mean()) < 0.06
    # common time effects: cross-sectional mean paths of pool and panel
    # controls co-move
    c = np.corrcoef(pool.mean(axis=0), panel.Y0[~panel.D].mean(axis=0))[0, 1]
    assert c > 0.9


def test_replicate_weights_is_paired_with_main_panel():
    p = DGPParams(rho_u=0.9, sd_nu=2.0)
    seed = np.random.SeedSequence(12345)
    out = replicate_weights(p, seed, 0, n_pool=300)
    s = {(r["resolution"], r["estimator"]): r["estimate"] for r in out["rows"]}
    d = simulate_panel(p, np.random.default_rng(np.random.SeedSequence(12345)))
    res = standard_resolutions(60, 36)
    for k in ("M", "Y"):
        Yr = residualize_on_covariates(res[k].aggregate(d.Y), d.X, d.D)
        assert s[(k, "SDID")] == pytest.approx(
            sdid(Yr, d.D, res[k].T0).estimate, abs=1e-12
        )
    assert s[("M", "omegaY-lambdaY")] == pytest.approx(
        s[("Y", "SDID")], abs=1e-12
    )


def test_drdid_failure_keeps_sdid_rows(monkeypatch):
    """A singular logit fit drops DRDID-A only, never the SDID rows."""
    import temporal_did.weightsim as ws

    def boom(*a, **k):
        raise np.linalg.LinAlgError("Singular matrix")

    monkeypatch.setattr(ws, "ipt_pscore", boom)
    p = DGPParams(n_units=40, min_treated=4)
    out = ws.replicate_weights(
        p, np.random.SeedSequence(1).spawn(1)[0], 0, n_pool=200
    )
    dr = [r for r in out["rows"] if r["estimator"] == "DRDID-A"]
    assert len(dr) == 1 and np.isnan(dr[0]["estimate"])
    assert any(
        r["estimator"] == "SDID" and np.isfinite(r["estimate"])
        for r in out["rows"]
    )


def test_weight_summaries_run_on_saved_format(tmp_path):
    """Write a three-replication condition in the saved format and
    summarise it.
    """
    import json

    import pandas as pd

    from temporal_did import weight_summaries as wr
    from temporal_did.weightsim import ETAS

    p = DGPParams()
    seeds = np.random.SeedSequence(7).spawn(3)
    outs = [
        replicate_weights(p, s, i, n_pool=300) for i, s in enumerate(seeds)
    ]
    rows = pd.DataFrame([x for o in outs for x in o["rows"]]).assign(
        condition="X"
    )
    diag = pd.DataFrame([x for o in outs for x in o["diag"]]).assign(
        condition="X"
    )
    lam = {
        f"{r}_{k}": np.array([o["lams"][r][k] for o in outs])
        for r in "MQY"
        for k in ("hat", "star")
    }
    lam["M_reg"] = np.array([o["lams"]["M"]["reg"] for o in outs])
    rows.to_csv(tmp_path / "X_rows.csv.gz", index=False)
    diag.to_csv(tmp_path / "X_diag.csv.gz", index=False)
    np.savez_compressed(tmp_path / "X_lambda.npz", **lam)
    (tmp_path / "metadata.json").write_text(
        json.dumps({"etas": list(ETAS), "conditions": {}})
    )
    res = wr.summarize(tmp_path, tmp_path / "summary")
    w = res["weights"].set_index("resolution")
    assert list(w.index) == ["M", "Q", "Y", "M-reg"]
    # aggregation can never lower the population risk of the optimal
    # weights
    assert w.loc["M", "risk_star"] <= w.loc["Q", "risk_star"] + 1e-9
    assert w.loc["Q", "risk_star"] <= w.loc["Y", "risk_star"] + 1e-9
    assert np.isfinite(res["contrasts"].ratio).all()
    assert len(res["decomposition"]) == 9
