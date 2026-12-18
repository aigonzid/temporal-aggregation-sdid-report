"""Analytic results for the idiosyncratic component y_it = u_it + nu_it.

u is a stationary AR(1) with autocorrelation rho and variance sd_u^2, nu
is white noise with variance sd_nu^2. For a baseline that weights
pre-treatment months with weights lambda (summing to one) and a
post-treatment horizon P, the unit level error contributed by y is

    e_i(lambda) = mean_{t in P} y_it - sum_t lambda_t y_it,

and its variance V(lambda) = lambda' S_pre lambda - 2 lambda' c + v_P is
the same for treated and control units. A DiD-type estimator with
treated mean and control weights omega inherits Var = V(lambda) (1/N_tr
+ ||omega||^2) from this component.

* ``baseline_variance``: V for an equally weighted window (DRDID-A,
  DRDID-B, DID).
* ``oracle_time_weights``: the lambda on the simplex that minimises V
  when lambda is restricted to be constant within the bins of a
  resolution. This is the population analogue of the SDID time-weight
  problem for this component (Arkhangelsky et al. 2021, eqs. 20 and 22).
  Coarser resolutions restrict lambda to block-constant profiles, so the
  minimum can only rise with aggregation; finer resolutions have more
  weights to estimate.
"""

from __future__ import annotations

import numpy as np
from scipy.optimize import minimize


def idiosyncratic_cov(
    T: int, rho: float, sd_u: float, sd_nu: float
) -> np.ndarray:
    t = np.arange(T)
    return sd_u**2 * rho ** np.abs(
        t[:, None] - t[None, :]
    ) + sd_nu**2 * np.eye(T)


def _moments(S, pre_bins, post):
    A = np.zeros((len(pre_bins), S.shape[0]))
    for j, b in enumerate(pre_bins):
        A[j, b] = 1.0 / len(b)
    p = np.zeros(S.shape[0])
    p[post] = 1.0 / len(post)
    return A @ S @ A.T, A @ S @ p, p @ S @ p


def baseline_variance(window, post, rho, sd_u, sd_nu, T=96) -> float:
    """V for an equally weighted baseline window."""
    S = idiosyncratic_cov(T, rho, sd_u, sd_nu)
    Spre, c, vP = _moments(S, [np.asarray(window)], np.asarray(post))
    return float(Spre[0, 0] - 2 * c[0] + vP)


def oracle_time_weights(
    pre_bins, post, rho, sd_u, sd_nu, T=96
) -> tuple[np.ndarray, float]:
    """Simplex weights on pre bins minimising V; return (weights, V)."""
    S = idiosyncratic_cov(T, rho, sd_u, sd_nu)
    Spre, c, vP = _moments(
        S, [np.asarray(b) for b in pre_bins], np.asarray(post)
    )
    k = len(pre_bins)

    def f(x):
        return x @ Spre @ x - 2 * x @ c + vP

    def g(x):
        return 2 * Spre @ x - 2 * c

    x0 = np.full(k, 1.0 / k)
    r = minimize(
        f,
        x0,
        jac=g,
        method="SLSQP",
        bounds=[(0, 1)] * k,
        constraints={
            "type": "eq",
            "fun": lambda x: x.sum() - 1,
            "jac": lambda x: np.ones_like(x),
        },
        options={"ftol": 1e-15, "maxiter": 2000},
    )
    return r.x, float(r.fun)
