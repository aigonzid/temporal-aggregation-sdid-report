"""Monte Carlo engine for the time-weight diagnostics.

One replication draws a monthly panel exactly as in the main experiment
(same ``simulate_panel`` and, for the reference conditions, the same
seeds, so every replication reproduces the corresponding panel of the
original study). Separate random streams, spawned from the replication
seed, draw (i) a pool of additional never-treated units sharing the
replication's common series and (ii) the cross-fitting folds. Nothing in
the pool or in the treated units' untreated outcomes is used by any
feasible procedure; the pool only provides population benchmarks for
evaluation.

Estimators and quantities recorded per resolution (M, Q, Y):

* SDID with synthdid defaults on covariate-residualised outcomes,
  jackknife SE;
* SDID with ridge-regularised monthly time weights, eta chosen by 5-fold
  cross-fitting over control units (``SDID-reg``), unit weights
  unchanged;
* weighted double differences combining unit weights and time weights
  from different resolutions (applied to the same monthly matrix), the
  infeasible oracle-lambda SDID (estimated unit weights, pool time
  weights) and SDID with uniform time or uniform unit weights;
* training and held-out prediction MSE of the time weights, their
  population risk on the pool, concentration on the monthly scale, and
  the treated counterfactual error of the time-weight prediction.
"""

from __future__ import annotations

import time
import traceback

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from .aggregation import standard_resolutions
from .dgp import DGPParams, draw_control_pool, simulate_panel, true_att
from .estimators import (
    SDIDResult,
    _with_intercept,
    drdid_imp,
    ipt_pscore,
    residualize_on_covariates,
    sdid,
    sdid_jackknife_se,
)
from .weights import (
    centred_risk,
    crossfit_time_weights,
    ess,
    expand_to_months,
    fit_time_weights,
    noise_level,
    population_time_weights,
    weighted_dd,
)

ETAS = (
    1e-6,
    0.01,
    0.03,
    0.1,
    0.3,
    1.0,
    3.0,
)  # pre-specified grid; 1e-6 = synthdid default
K_FOLDS = 5
N_POOL = 2000


def _jk_se(Yr, D, T0, omega, lam):
    """Fixed-weight jackknife (Algorithm 3) for arbitrary weights."""
    tr = np.asarray(D, bool)
    order = np.concatenate([np.flatnonzero(~tr), np.flatnonzero(tr)])
    r = SDIDResult(
        np.nan,
        omega,
        lam,
        Yr[order],
        int((~tr).sum()),
        T0,
        np.nan,
        np.nan,
        np.nan,
    )
    return sdid_jackknife_se(r)


def _folds(n: int, rng: np.random.Generator, K: int = K_FOLDS) -> np.ndarray:
    f = np.arange(n) % K
    return rng.permutation(f)


def _restrict(params: DGPParams, T_pre: int | None):
    first = 0 if T_pre is None else params.adoption_month - T_pre
    months = np.arange(first, params.adoption_month + params.horizon)
    return first, months


def replicate_weights(
    params: DGPParams,
    seed: np.random.SeedSequence,
    rep: int,
    T_pre: int | None = None,
    n_pool: int = N_POOL,
) -> dict:
    """One replication of the time-weight diagnostics."""
    # 1. Draw one monthly panel and retain its untreated potential
    # outcomes.
    rng = np.random.default_rng(seed)
    data = simulate_panel(params, rng)

    # Keep the independent control pool and CV split on separate random
    # streams.
    pool_ss, fold_ss = seed.spawn(2)
    adopt, H = params.adoption_month, params.horizon
    first, months = _restrict(params, T_pre)
    Y, D, X = data.Y[:, months], data.D, data.X
    Y0 = data.Y0[:, months]
    pool_Y0, pool_X = draw_control_pool(
        params, data, np.random.default_rng(pool_ss), n_pool
    )
    pool_Y0 = pool_Y0[:, months]
    resolutions = standard_resolutions(
        adopt - first, H
    )  # months re-indexed from 0
    target = true_att(params)
    ctrl = ~D
    folds = _folds(int(ctrl.sum()), np.random.default_rng(fold_ss))
    base = {
        "rep": rep,
        "n_treated": int(D.sum()),
        "n_controls": int(ctrl.sum()),
        "target": target,
    }
    rows, diag, lams = [], [], {}
    fits = {}
    # 2. Fit each resolution on the same simulated units and
    # post-treatment horizon.
    for resolution_name, resolution in resolutions.items():
        T0 = resolution.T0
        widths = np.array([len(b) for b in resolution.pre_bins])
        Ya = resolution.aggregate(Y)
        Yr = residualize_on_covariates(Ya, X, D)
        fit = sdid(Yr, D, T0)
        fits[resolution_name] = (fit, widths)
        rows.append(
            {
                **base,
                "resolution": resolution_name,
                "estimator": "SDID",
                "estimate": fit.estimate,
                "se": sdid_jackknife_se(fit),
            }
        )
        # 3. Evaluate prediction risk with the extra control pool.
        # These weights are infeasible in an empirical application.
        Pa = resolution.aggregate(pool_Y0)
        Pr = residualize_on_covariates(Pa, pool_X, np.zeros(len(Pa), bool))
        A_p, b_p = Pr[:, :T0], Pr[:, T0:].mean(axis=1)
        lam_star = population_time_weights(A_p, b_p)
        uniform_time_weights = np.full(T0, 1.0 / T0)
        # 4. Use the same folds at every resolution to keep prediction
        # errors paired.
        etas = ETAS if resolution_name == "M" else (ETAS[0],)
        cv = crossfit_time_weights(Ya, X, ctrl, T0, folds, etas)
        # training error of the full-sample default weights
        A_c, b_c = Yr[ctrl, :T0], Yr[ctrl, T0:].mean(axis=1)
        lam0_full = float(b_c.mean() - A_c.mean(axis=0) @ fit.lam)
        train_full = float(np.mean((b_c - lam0_full - A_c @ fit.lam) ** 2))
        # treated counterfactual error of the time-weight prediction
        # (uses true Y0; evaluation only). Residualisation coefficients
        # come from controls only.
        Y0r = resolution.aggregate(Y0) - (Ya - Yr)
        tr_cf = float(
            Y0r[D, T0:].mean() - lam0_full - Y0r[D, :T0].mean(axis=0) @ fit.lam
        )
        lam_m = expand_to_months(fit.lam, widths)
        lams[resolution_name] = {
            "hat": lam_m,
            "star": expand_to_months(lam_star, widths),
        }
        diagnostics = {
            **base,
            "resolution": resolution_name,
            "T0": T0,
            "train_mse_cf": float(cv["train_mse"][0]),
            "valid_mse_cf": float(cv["valid_mse"][0]),
            "train_mse_full": train_full,
            "risk_hat": centred_risk(A_p, b_p, fit.lam),
            "risk_star": centred_risk(A_p, b_p, lam_star),
            "risk_uniform": centred_risk(A_p, b_p, uniform_time_weights),
            "ess_month_hat": ess(lam_m),
            "ess_month_star": ess(lams[resolution_name]["star"]),
            "ess_unit": ess(fit.omega),
            "dist_star": float(
                np.linalg.norm(lam_m - lams[resolution_name]["star"])
            ),
            "treated_cf_err": tr_cf,
            "noise_level": fit.noise_level,
            "zeta_omega": fit.zeta_omega,
            "lambda_iter": fit.info.get("lambda_iter", np.nan),
            "omega_iter": fit.info.get("omega_iter", np.nan),
        }
        # 5. Hold one set of weights fixed to isolate the other
        # component.
        for name, unit_weights, time_weights in (
            ("SDID-oracle-lambda", fit.omega, lam_star),
            (
                "SDID-time",
                np.full(len(fit.omega), 1 / len(fit.omega)),
                fit.lam,
            ),
            ("SDID-unit", fit.omega, uniform_time_weights),
        ):
            rows.append(
                {
                    **base,
                    "resolution": resolution_name,
                    "estimator": name,
                    "estimate": weighted_dd(
                        Yr, D, T0, unit_weights, time_weights
                    ),
                    "se": _jk_se(Yr, D, T0, unit_weights, time_weights),
                }
            )
        if resolution_name == "M":
            # 6. Tune eta using held-out control MSE, then refit on all
            # controls. The unit weights stay fixed; the comparison
            # isolates time weights.
            sigma = noise_level(A_c)
            selected_index = int(np.argmin(cv["valid_mse"]))
            for eta_index, eta in enumerate(etas):
                lam_e, _, _ = fit_time_weights(A_c, b_c, eta, sigma)
                diagnostics[f"valid_mse_eta{eta_index}"] = float(
                    cv["valid_mse"][eta_index]
                )
                diagnostics[f"train_mse_eta{eta_index}"] = float(
                    cv["train_mse"][eta_index]
                )
                diagnostics[f"risk_eta{eta_index}"] = centred_risk(
                    A_p, b_p, lam_e
                )
                diagnostics[f"ess_eta{eta_index}"] = ess(lam_e)
                estimate = weighted_dd(Yr, D, T0, fit.omega, lam_e)
                rows.append(
                    {
                        **base,
                        "resolution": resolution_name,
                        "estimator": f"SDID-eta{eta_index}",
                        "estimate": estimate,
                        "se": np.nan,
                    }
                )
                if eta_index == selected_index:
                    rows.append(
                        {
                            **base,
                            "resolution": resolution_name,
                            "estimator": "SDID-reg",
                            "estimate": estimate,
                            "se": _jk_se(Yr, D, T0, fit.omega, lam_e),
                        }
                    )
                    diagnostics.update(
                        {
                            "eta_selected": eta,
                            "risk_reg": centred_risk(A_p, b_p, lam_e),
                            "ess_month_reg": ess(lam_e),
                        }
                    )
                    lams["M"]["reg"] = lam_e
        diag.append(diagnostics)
    # 7. Exchange the two sets of weights across resolutions on the
    # monthly panel. This separates the contribution of unit weights
    # from that of time weights.
    YrM = residualize_on_covariates(resolutions["M"].aggregate(Y), X, D)
    sM = fits["M"][0]
    for unit_resolution in ("M", "Q", "Y"):
        for time_resolution in ("M", "Q", "Y"):
            unit_weights = fits[unit_resolution][0].omega
            time_weights = expand_to_months(
                fits[time_resolution][0].lam, fits[time_resolution][1]
            )
            rows.append(
                {
                    **base,
                    "resolution": "M",
                    "estimator": (
                        f"omega{unit_resolution}-lambda{time_resolution}"
                    ),
                    "estimate": weighted_dd(
                        YrM, D, sM.T0, unit_weights, time_weights
                    ),
                    "se": np.nan,
                }
            )
    # 8. Fixed-window benchmarks (identical at every resolution).
    YM = resolutions["M"].aggregate(Y)
    T0m = resolutions["M"].T0
    post = YM[:, T0m:].mean(axis=1)
    pre12 = YM[:, T0m - 12 : T0m].mean(axis=1)
    # DRDID failures (singular logit Hessian under separation,
    # non-convergent IPT) are recorded as missing for DRDID only; the
    # SDID rows are kept.
    try:
        ps = ipt_pscore(D, _with_intercept(X, len(D)))
        drdid_fit = drdid_imp(post - pre12, D, X, ps)
        drdid_estimate, drdid_se = drdid_fit.estimate, drdid_fit.se
    except (FloatingPointError, np.linalg.LinAlgError):
        drdid_estimate, drdid_se = np.nan, np.nan
    rows.append(
        {
            **base,
            "resolution": "M",
            "estimator": "DRDID-A",
            "estimate": drdid_estimate,
            "se": drdid_se,
        }
    )
    did_fit = sdid(YrM, D, T0m, method="did")
    rows.append(
        {
            **base,
            "resolution": "M",
            "estimator": "DID",
            "estimate": did_fit.estimate,
            "se": sdid_jackknife_se(did_fit),
        }
    )
    return {"rows": rows, "diag": diag, "lams": lams}


def replicate_bootstrap(
    params: DGPParams, seed: np.random.SeedSequence, rep: int, B: int = 100
) -> list:
    """Jackknife (fixed weights) versus unit bootstrap that re-estimates
    all SDID weights and the covariate residualisation (Algorithm 2), at
    M and Y.
    """
    rng = np.random.default_rng(seed)
    data = simulate_panel(params, rng)
    (boot_ss,) = seed.spawn(1)
    bootstrap_rng = np.random.default_rng(boot_ss)
    resolutions = standard_resolutions(params.adoption_month, params.horizon)
    D, X = data.D, data.X
    N = len(D)
    rows = []
    draws = []

    # Draw units, not months, and reuse the indices at both resolutions.
    # Exclude resamples without treated units or with fewer than two
    # controls.
    while len(draws) < B:
        sample_indices = bootstrap_rng.integers(0, N, N)
        if 0 < D[sample_indices].sum() < N - 1:
            draws.append(sample_indices)
    for resolution_name in ("M", "Y"):
        resolution = resolutions[resolution_name]
        Ya = resolution.aggregate(data.Y)
        fit = sdid(residualize_on_covariates(Ya, X, D), D, resolution.T0)
        bootstrap_estimates = []
        for sample_indices in draws:
            # Refit both the covariate adjustment and SDID in each
            # resample.
            Y_boot = residualize_on_covariates(
                Ya[sample_indices], X[sample_indices], D[sample_indices]
            )
            boot_fit = sdid(Y_boot, D[sample_indices], resolution.T0)
            bootstrap_estimates.append(boot_fit.estimate)
        bootstrap_estimates = np.array(bootstrap_estimates)
        rows.append(
            {
                "rep": rep,
                "resolution": resolution_name,
                "estimate": fit.estimate,
                "se_jackknife": sdid_jackknife_se(fit),
                "se_bootstrap": float(bootstrap_estimates.std(ddof=1)),
                "target": true_att(params),
            }
        )
    return rows


def _chunk(fn, params, seeds, reps, kw):
    outputs, failures = [], []
    for seed, rep in zip(seeds, reps):
        try:
            outputs.append(fn(params, seed, rep, **kw))
        except Exception as exc:  # recorded, never silently dropped
            failures.append(
                {
                    "rep": rep,
                    "error": repr(exc),
                    "trace": traceback.format_exc(),
                }
            )
    return outputs, failures


def run_condition(
    fn,
    params: DGPParams,
    n_reps: int,
    base_seed: int,
    n_jobs: int = 2,
    chunk: int = 20,
    **kw,
) -> dict:
    # Assign the random streams before distributing the work across
    # processes.
    seeds = np.random.SeedSequence(base_seed).spawn(n_reps)
    idx = list(range(n_reps))
    t0 = time.time()
    res = Parallel(n_jobs=n_jobs)(
        delayed(_chunk)(
            fn, params, seeds[i : i + chunk], idx[i : i + chunk], kw
        )
        for i in range(0, n_reps, chunk)
    )
    outs, fails = [], []
    for chunk_outputs, chunk_failures in res:
        outs.extend(chunk_outputs)
        fails.extend(chunk_failures)
    return {
        "outs": outs,
        "failures": pd.DataFrame(fails),
        "runtime_sec": time.time() - t0,
    }
