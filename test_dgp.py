import numpy as np
import pytest

from temporal_did.dgp import (
    DGPParams,
    _stationary_ar1,
    effect_path,
    simulate_panel,
    true_att,
)


@pytest.mark.parametrize("rho", [0.3, 0.9, 0.98])
def test_ar1_has_intended_autocorrelation_and_variance(rho):
    x = _stationary_ar1(np.random.default_rng(7), 4000, 96, rho, 1.0)
    assert abs(x.var() - 1.0) < 0.03
    # lag-1 and lag-12 autocorrelation pooled over series
    for lag in (1, 12):
        c = np.mean(x[:, lag:] * x[:, :-lag]) / x.var()
        assert abs(c - rho**lag) < 0.03


def test_transitory_noise_is_white():
    p = DGPParams(sd_nu=2.0)
    d = simulate_panel(p, np.random.default_rng(3))
    nu = d.components["nu"]
    assert abs(nu.std() - 2.0) < 0.05
    assert abs(np.mean(nu[:, 1:] * nu[:, :-1]) / nu.var()) < 0.03


def test_treatment_starts_at_adoption_and_only_for_treated():
    p = DGPParams()
    d = simulate_panel(p, np.random.default_rng(11))
    diff = d.Y - d.Y0
    assert np.all(diff[:, : p.adoption_month] == 0)
    assert np.all(diff[~d.D] == 0)
    np.testing.assert_allclose(diff[d.D][:, p.adoption_month :], p.tau)


def test_true_att_profiles():
    p = DGPParams()
    assert true_att(p) == pytest.approx(-1.0)
    g = p.with_(effect_profile="gradual")
    assert true_att(g) == pytest.approx(-(6.5 + 24) / 36)
    path = effect_path(g)
    assert path[p.adoption_month] == pytest.approx(-1 / 12)
    assert path[p.adoption_month + 11] == pytest.approx(-1.0)


def test_treated_share_and_overlap():
    p = DGPParams()
    shares, pmax = [], []
    for s in range(200):
        d = simulate_panel(p, np.random.default_rng(s))
        shares.append(d.D.mean())
        pmax.append(d.components["pscore"].max())
    assert abs(np.mean(shares) - 0.25) < 0.01
    assert np.quantile(pmax, 0.99) < 0.95


def test_assignment_independent_of_idiosyncratic_shocks():
    p = DGPParams()
    corr = []
    for s in range(300):
        d = simulate_panel(p, np.random.default_rng(1000 + s))
        u_post = d.components["u"][:, 60:].mean(axis=1)
        corr.append(np.corrcoef(d.D, u_post)[0, 1])
    assert abs(np.mean(corr)) < 0.02
