"""Paired Monte Carlo engine.

Every replication draws ONE monthly panel. All resolutions are built
from that same panel, so the treatment assignment, covariates and every
monthly outcome are shared across resolutions and estimators (common
random numbers). Each replication has its own
``numpy.random.SeedSequence`` child, so results do not depend on the
number of worker processes.
"""

from __future__ import annotations

import time
import traceback
from dataclasses import dataclass

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from .aggregation import Resolution, standard_resolutions, timing_resolutions
from .dgp import DGPParams, effect_path, simulate_panel, true_att
from .estimators import (
    _with_intercept,
    drdid_imp,
    ipt_pscore,
    residualize_on_covariates,
    sdid,
    sdid_diagnostics,
    sdid_jackknife_se,
)

SDID_VARIANTS = ("SDID", "SDID-unit", "SDID-time")
_METHOD = {
    "SDID": "sdid",
    "SDID-unit": "sdid_unit_only",
    "SDID-time": "sdid_time_only",
    "DID": "did",
}


@dataclass(frozen=True)
class Scenario:
    name: str
    params: DGPParams
    kind: str = "main"  # "main" or "timing"
    description: str = ""


def _bin_lags(res: Resolution, adoption: int) -> np.ndarray:
    """Months between the centre of each pre-period bin and the adoption
    date.
    """
    return np.array([adoption - (b.mean() + 0.5) for b in res.pre_bins])


def _history_summaries(
    res: Resolution, Ya: np.ndarray, adoption: int
) -> np.ndarray:
    """Pre-treatment outcome summaries on fixed calendar years
    (level-free).

    H1 = mean of the last pre-treatment year minus the mean of earlier
    years; H2 = OLS slope of the annual means on the year index. Both
    are computed from annual windows, which every standard resolution
    can reproduce exactly, so the summaries do not depend on the
    resolution. Unit levels alpha_i cancel.
    """
    n_years = adoption // 12
    ann = np.column_stack(
        [
            res.window_mean(Ya, np.arange(12 * k, 12 * k + 12))
            for k in range(n_years)
        ]
    )
    h1 = ann[:, -1] - ann[:, :-1].mean(axis=1)
    yr = np.arange(n_years) - (n_years - 1) / 2
    h2 = ann @ yr / (yr @ yr)
    return np.column_stack([h1, h2])


def _sdid_rows(
    Ya, D, X, res, adoption, variants=SDID_VARIANTS, unadjusted=True
):
    """SDID-type estimators on covariate-residualised outcomes (primary)
    and, optionally, on raw outcomes (suffix '-noX').
    """
    rows, diags = [], []
    Yr = residualize_on_covariates(Ya, X, D)
    for name in variants:
        fit = sdid(Yr, D, res.T0, method=_METHOD[name])
        rows.append((name, fit.estimate, sdid_jackknife_se(fit)))
        if name == "SDID":
            diagnostics = sdid_diagnostics(fit, _bin_lags(res, adoption))
            diagnostics["resolution"] = res.name
            diags.append(diagnostics)
    did_fit = sdid(Yr, D, res.T0, method="did")
    rows.append(("DID", did_fit.estimate, sdid_jackknife_se(did_fit)))
    if unadjusted:
        sdid_raw = sdid(Ya, D, res.T0, method="sdid")
        rows.append(
            ("SDID-noX", sdid_raw.estimate, sdid_jackknife_se(sdid_raw))
        )
        did_raw = sdid(Ya, D, res.T0, method="did")
        rows.append(("DID-noX", did_raw.estimate, sdid_jackknife_se(did_raw)))
    return rows, diags


def _safe_drdid(dy, D, X, pscore):
    """DRDID, recording numerical failures for this estimator only."""
    try:
        r = drdid_imp(dy, D, X, pscore)
        return r.estimate, r.se, r.info["ipt_converged"], ""
    except (np.linalg.LinAlgError, FloatingPointError, ValueError) as exc:
        return np.nan, np.nan, False, repr(exc)


def replicate_main(
    params: DGPParams,
    seed: np.random.SeedSequence,
    rep: int,
    resolutions: dict[str, Resolution] | None = None,
) -> tuple[list, list]:
    """One replication of the main (calendar-aligned) design."""
    rng = np.random.default_rng(seed)
    data = simulate_panel(params, rng)
    adopt, H = params.adoption_month, params.horizon
    if resolutions is None:
        resolutions = standard_resolutions(adopt, H)
    target = true_att(params)
    D, X = data.D, data.X
    # Reuse the propensity score at each resolution: treatment and X are
    # fixed.
    Z = _with_intercept(X, len(D))
    ps = ipt_pscore(D, Z)
    post = np.arange(adopt, adopt + H)
    pre12 = np.arange(adopt - 12, adopt)
    rows, diags = [], []
    base = {"rep": rep, "n_treated": data.n_treated, "target": target}
    # Use the same monthly draw at each resolution. Do not simulate
    # again here.
    for resolution_name, res in resolutions.items():
        Ya = res.aggregate(data.Y)
        resolution_target = true_att(params, res.post_months)
        estimator_rows, weight_diagnostics = _sdid_rows(Ya, D, X, res, adopt)
        for d in weight_diagnostics:
            diags.append({**base, **d})
        # DRDID-A uses a fixed 12-month baseline; DRDID-B uses the last
        # bin. Only the latter changes its baseline when we aggregate
        # the data.
        y_post = Ya[:, res.T0 :].mean(axis=1)  # equal-width post bins
        y_post_w = res.window_mean(Ya, post)
        y_pre12 = res.window_mean(Ya, pre12)
        hist = _history_summaries(res, Ya, adopt)
        convergence, errors = {}, {}
        for name, dy, covariates, propensity_scores in (
            ("DRDID-A", y_post_w - y_pre12, X, ps),
            ("DRDID-B", y_post - Ya[:, res.T0 - 1], X, ps),
            ("DRDID-H", y_post_w - y_pre12, np.column_stack([X, hist]), None),
        ):
            estimate, se, converged, error = _safe_drdid(
                dy, D, covariates, propensity_scores
            )
            estimator_rows.append((name, estimate, se))
            convergence[name], errors[name] = converged, error
        for estimator, estimate, se in estimator_rows:
            rows.append(
                {
                    **base,
                    "resolution": resolution_name,
                    "estimator": estimator,
                    "estimate": estimate,
                    "se": se,
                    "own_target": resolution_target,
                    "ipt_converged": convergence.get(estimator, np.nan),
                    "error": errors.get(estimator, ""),
                }
            )
    return rows, diags


def replicate_timing(
    params: DGPParams,
    seed: np.random.SeedSequence,
    rep: int,
    profiles=("constant", "gradual"),
) -> tuple[list, list]:
    """One replication of the mid-year adoption design, for several
    effect profiles.

    The untreated panel is drawn once; treated outcomes are rebuilt for
    each homogeneous effect profile from the same Y(0).
    """
    rng = np.random.default_rng(seed)
    data = simulate_panel(params, rng)
    adopt, H = params.adoption_month, params.horizon
    resolutions = timing_resolutions(adopt, H, params.n_months)
    D, X = data.D, data.X
    ps = ipt_pscore(D, _with_intercept(X, len(D)))
    rows, diags = [], []
    # Hold the untreated outcomes fixed while changing the effect
    # profile.
    for profile in profiles:
        profile_params = params.with_(effect_profile=profile)
        Y = data.Y0 + D[:, None] * effect_path(profile_params)[None, :]
        target = true_att(profile_params)
        for resolution_name, res in resolutions.items():
            Ya = res.aggregate(Y)
            resolution_target = true_att(profile_params, res.post_months)
            estimator_rows, weight_diagnostics = _sdid_rows(
                Ya, D, X, res, adopt, variants=("SDID",)
            )
            base = {
                "rep": rep,
                "profile": profile,
                "n_treated": data.n_treated,
                "target": target,
            }
            for d in weight_diagnostics:
                diags.append({**base, **d})
            # Take the last 12 included pre-treatment months. Under
            # calendar aggregation the mixed treatment year is excluded.
            first_post = res.post_bins[0][0]
            last_pre = res.pre_bins[-1][-1]
            pre12 = np.arange(last_pre - 11, last_pre + 1)
            y_post = Ya[:, res.T0 :].mean(axis=1)
            fixed_baseline = _safe_drdid(
                y_post - res.window_mean(Ya, pre12), D, X, ps
            )
            last_bin_baseline = _safe_drdid(
                y_post - Ya[:, res.T0 - 1], D, X, ps
            )
            estimator_rows += [
                ("DRDID-A", fixed_baseline[0], fixed_baseline[1]),
                ("DRDID-B", last_bin_baseline[0], last_bin_baseline[1]),
            ]
            for estimator, estimate, se in estimator_rows:
                rows.append(
                    {
                        **base,
                        "resolution": resolution_name,
                        "estimator": estimator,
                        "estimate": estimate,
                        "se": se,
                        "own_target": resolution_target,
                        "post_start": first_post,
                        "pre_end": last_pre,
                        "n_pre_months": len(res.pre_months),
                    }
                )
    return rows, diags


def _run_chunk(scenario: Scenario, seeds, reps):
    rows, diags, failures = [], [], []
    replicate = replicate_main if scenario.kind == "main" else replicate_timing
    for seed, rep in zip(seeds, reps):
        try:
            new_rows, new_diagnostics = replicate(scenario.params, seed, rep)
            rows += new_rows
            diags += new_diagnostics
        except Exception as exc:  # recorded, never silently dropped
            failures.append(
                {
                    "rep": rep,
                    "error": repr(exc),
                    "trace": traceback.format_exc(),
                }
            )
    return rows, diags, failures


def run_scenario(
    scenario: Scenario,
    n_reps: int,
    base_seed: int,
    n_jobs: int = 2,
    chunk: int = 25,
) -> dict:
    """Run ``n_reps`` paired replications; returns raw estimates,
    diagnostics, failures.
    """
    # One independent random stream per replication, regardless of
    # worker count.
    seeds = np.random.SeedSequence(base_seed).spawn(n_reps)
    idx = list(range(n_reps))
    # Group replications for parallel execution without changing their
    # seeds.
    chunks = [
        (seeds[i : i + chunk], idx[i : i + chunk])
        for i in range(0, n_reps, chunk)
    ]
    t0 = time.time()
    out = Parallel(n_jobs=n_jobs)(
        delayed(_run_chunk)(scenario, s, r) for s, r in chunks
    )
    rows, diags, fails = [], [], []
    for chunk_rows, chunk_diagnostics, chunk_failures in out:
        rows.extend(chunk_rows)
        diags.extend(chunk_diagnostics)
        fails.extend(chunk_failures)
    # Keep one row per replication, resolution and estimator; failures
    # are separate.
    est = pd.DataFrame(rows)
    est.insert(0, "scenario", scenario.name)
    dg = pd.DataFrame(diags)
    if len(dg):
        dg.insert(0, "scenario", scenario.name)
    return {
        "estimates": est,
        "diagnostics": dg,
        "failures": pd.DataFrame(fails),
        "runtime_sec": time.time() - t0,
    }
