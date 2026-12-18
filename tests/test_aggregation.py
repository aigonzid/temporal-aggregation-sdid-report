import numpy as np
import pytest

from temporal_did.aggregation import (
    aggregate_counts,
    aggregate_mean,
    make_bins,
    standard_resolutions,
    timing_resolutions,
)
from temporal_did.dgp import DGPParams, simulate_panel
from temporal_did.estimators import residualize_on_covariates


@pytest.fixture(scope="module")
def panel():
    return simulate_panel(DGPParams(), np.random.default_rng(1))


def test_quarterly_and_yearly_means_match_reshape(panel):
    Y = panel.Y
    res = standard_resolutions(60, 36)
    q = res["Q"].aggregate(Y)
    y = res["Y"].aggregate(Y)
    np.testing.assert_allclose(q, Y.reshape(Y.shape[0], -1, 3).mean(axis=2))
    np.testing.assert_allclose(y, Y.reshape(Y.shape[0], -1, 12).mean(axis=2))


def test_aggregation_preserves_overall_mean(panel):
    Y = panel.Y
    res = standard_resolutions(60, 36)
    for r in res.values():
        A = r.aggregate(Y)
        w = r.widths / r.widths.sum()
        np.testing.assert_allclose(A @ w, Y.mean(axis=1))


def test_same_underlying_months_at_every_resolution():
    res = standard_resolutions(60, 36)
    for r in res.values():
        assert np.array_equal(np.sort(r.pre_months), np.arange(60))
        assert np.array_equal(np.sort(r.post_months), np.arange(60, 96))


def test_no_treated_month_in_pre_history():
    for r in standard_resolutions(60, 36).values():
        assert r.pre_months.max() < 60 <= r.post_months.min()
    for r in timing_resolutions(54, 36, 96).values():
        assert r.pre_months.max() < 54 <= r.post_months.min()


def test_counts_aggregate_by_summing_counts_and_exposure():
    rng = np.random.default_rng(0)
    E = rng.uniform(50, 150, (5, 24))
    C = rng.poisson(E * 0.05).astype(float)
    bins = make_bins(0, 24, 12)
    c, e, rate = aggregate_counts(C, E, bins)
    np.testing.assert_allclose(c.sum(axis=1), C.sum(axis=1))
    np.testing.assert_allclose(e.sum(axis=1), E.sum(axis=1))
    np.testing.assert_allclose(rate, c / e)
    # exposure-weighted mean of monthly rates equals the ratio of sums
    np.testing.assert_allclose(aggregate_mean(C / E, bins, exposure=E), rate)
    # the unweighted mean of monthly rates is in general different
    assert not np.allclose(aggregate_mean(C / E, bins), rate)


def test_partial_bins_are_rejected():
    with pytest.raises(ValueError):
        make_bins(0, 20, 12)


def test_window_mean_recovered_from_aggregates(panel):
    res = standard_resolutions(60, 36)
    win = np.arange(48, 60)
    ref = panel.Y[:, win].mean(axis=1)
    for r in res.values():
        np.testing.assert_allclose(
            r.window_mean(r.aggregate(panel.Y), win), ref
        )
    with pytest.raises(ValueError):
        res["Y"].window_mean(res["Y"].aggregate(panel.Y), np.arange(54, 60))


def test_timing_resolutions():
    r = timing_resolutions(54, 36, 96)
    assert all(len(b) == 12 for b in r["PY"].pre_bins + r["PY"].post_bins)
    assert r["PY"].pre_bins[0][0] == 6 and r["PY"].post_bins[-1][-1] == 89
    assert r["CY"].pre_bins[-1][-1] == 47 and r["CY"].post_bins[0][0] == 60
    assert r["CY"].post_bins[-1][-1] == 95
    assert set(r["CY"].excluded) == set(range(48, 60))
    for k in ("M", "Q", "PY"):
        assert np.array_equal(r[k].post_months, np.arange(54, 90))


def test_residualisation_commutes_with_aggregation(panel):
    res = standard_resolutions(60, 36)["Q"]
    a = res.aggregate(residualize_on_covariates(panel.Y, panel.X, panel.D))
    b = residualize_on_covariates(res.aggregate(panel.Y), panel.X, panel.D)
    np.testing.assert_allclose(a, b, atol=1e-10)
