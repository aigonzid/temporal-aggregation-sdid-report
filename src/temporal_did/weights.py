"""Diagnostics for the SDID time-weight estimation problem.

Notation. For control units i and pre-treatment bins t = 1..T0 at a
given resolution, let A (N_co x T0) hold the pre-treatment outcomes and
b (N_co) the mean outcome over the fixed post-treatment horizon. The
SDID time weights (Arkhangelsky et al. 2021, eq. 6 and footnote 3;
synthdid ``sc.weight.fw``) solve

    min_{lambda_0, lambda in simplex}  zeta_l^2 ||lambda||^2
        + (1/N_co) sum_i (lambda_0 + A_i lambda - b_i)^2,

with zeta_l = eta_l * sigma_hat and synthdid's default eta_l = 1e-6. The
intercept is concentrated out by centring the columns of [A, b]. The
fitted pair (lambda_0, lambda) predicts a control unit's post-treatment
mean from its own pre-treatment history; this module evaluates that
prediction out of sample.

* ``fit_time_weights`` the synthdid two-stage Frank-Wolfe fit for any
  eta.
* ``crossfit_time_weights`` K-fold cross-fitting over control units:
  training and held-out prediction errors for a grid of eta.
* ``population_time_weights`` simplex least squares on a large pool of
  additional controls (an approximation to the population-optimal
  weights; evaluation only).
* ``centred_risk`` prediction risk of given weights on the pool, with
  the intercept set optimally (so that only the time-weight vector is
  evaluated).
* ``expand_to_months`` weights on bins mapped to the monthly scale.
"""

from __future__ import annotations

import numpy as np
from scipy.optimize import minimize

from .estimators import _sc_weight_fw, _sparsify


def noise_level(Yco_pre: np.ndarray) -> float:
    """synthdid noise level: s.d. of first differences of control
    pre-period outcomes.
    """
    return float(np.std(np.diff(Yco_pre, axis=1), ddof=1))


def fit_time_weights(
    A: np.ndarray,
    b: np.ndarray,
    eta: float = 1e-6,
    sigma: float | None = None,
    max_iter: int = 10_000,
    max_iter_pre_sparsify: int = 100,
) -> tuple[np.ndarray, float, int]:
    """SDID time weights with zeta_l = eta * sigma (synthdid defaults
    otherwise).

    Returns (lambda, lambda_0, iterations). lambda_0 is the intercept
    implied by centring: mean(b) - mean(A, axis=0) @ lambda.
    """
    # For cross-validation, sigma must come from the training controls
    # only.
    sigma = noise_level(A) if sigma is None else sigma
    zeta = eta * sigma
    min_dec = 1e-5 * sigma
    M = np.ascontiguousarray(np.column_stack([A, b]), dtype=float)
    T0 = A.shape[1]
    # Match the two-stage optimization in synthdid: start with uniform
    # weights, then sparsify the initial fit before the longer
    # optimization.
    lam, it1, _ = _sc_weight_fw(
        M, zeta, True, np.full(T0, 1.0 / T0), min_dec, max_iter_pre_sparsify
    )
    lam, it2, _ = _sc_weight_fw(
        M, zeta, True, _sparsify(lam), min_dec, max_iter
    )
    lam0 = float(b.mean() - A.mean(axis=0) @ lam)
    return lam, lam0, it1 + it2


def residualize_split(
    Y: np.ndarray, X: np.ndarray, fit_rows: np.ndarray
) -> np.ndarray:
    """Period-by-period residualisation on X with coefficients fitted on
    ``fit_rows`` only.
    """
    Z = np.column_stack([np.ones(len(X)), X])
    B = np.linalg.lstsq(Z[fit_rows], Y[fit_rows], rcond=None)[0]
    return Y - Z[:, 1:] @ B[1:]


def fold_fit(
    Y_agg: np.ndarray,
    X: np.ndarray,
    tr: np.ndarray,
    va: np.ndarray,
    T0: int,
    etas: tuple,
) -> list:
    """Fit time weights on training controls ``tr`` and score held-out
    controls ``va``.

    Residualisation coefficients and sigma_hat use the training controls
    only. Returns, for each eta, (lambda, lambda_0, training MSE,
    held-out squared errors).
    """
    # Fit the covariate adjustment before looking at held-out outcomes.
    Yr = residualize_split(Y_agg, X, tr)
    A_tr, b_tr = Yr[tr, :T0], Yr[tr, T0:].mean(axis=1)
    A_va, b_va = Yr[va, :T0], Yr[va, T0:].mean(axis=1)
    sigma = noise_level(A_tr)
    fits = []
    for eta in etas:
        lam, lam0, _ = fit_time_weights(A_tr, b_tr, eta, sigma)
        train_error = float(np.mean((b_tr - lam0 - A_tr @ lam) ** 2))
        validation_errors = (b_va - lam0 - A_va @ lam) ** 2
        fits.append((lam, lam0, train_error, validation_errors))
    return fits


def crossfit_time_weights(
    Y_agg: np.ndarray,
    X: np.ndarray,
    controls: np.ndarray,
    T0: int,
    folds: np.ndarray,
    etas: tuple,
) -> dict:
    """K-fold cross-fitting of time weights over control units.

    For each fold k the weights are fitted on the other folds
    (``fold_fit``) and used to predict the post-treatment mean of the
    held-out controls from their own pre-treatment histories. Treated
    units are never used. Returns arrays over etas: training MSE
    (in-sample, averaged over folds) and held-out MSE (pooled over all
    controls).
    """
    control_indices = np.flatnonzero(controls)
    n_folds = int(folds.max()) + 1
    train_mse = np.zeros(len(etas))
    validation_sse = np.zeros(len(etas))
    for fold in range(n_folds):
        training_controls = control_indices[folds != fold]
        held_out_controls = control_indices[folds == fold]
        fits = fold_fit(
            Y_agg, X, training_controls, held_out_controls, T0, etas
        )
        for eta_index, (_, _, fold_train_mse, squared_errors) in enumerate(
            fits
        ):
            train_mse[eta_index] += fold_train_mse / n_folds
            validation_sse[eta_index] += squared_errors.sum()
    # Pool squared errors across units rather than giving each fold
    # equal weight.
    return {
        "train_mse": train_mse,
        "valid_mse": validation_sse / len(control_indices),
    }


def population_time_weights(A: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Fit unpenalized simplex weights on the additional control pool.

    This finite pool approximates the population optimum; it is not used
    to choose the feasible estimator or its penalty.
    """
    # Centre outcomes to concentrate out the intercept on the evaluation
    # pool.
    Ac = A - A.mean(axis=0)
    bc = b - b.mean()
    n = len(b)
    G = Ac.T @ Ac / n
    c = Ac.T @ bc / n
    T0 = A.shape[1]
    scale = np.trace(G) / T0

    # The quadratic objective is centred least squares up to a constant.
    # Scaling the objective and gradient leaves the minimizer unchanged.
    def objective(x):
        return (x @ G @ x - 2 * x @ c) / scale

    def gradient(x):
        return (2 * G @ x - 2 * c) / scale

    solution = minimize(
        objective,
        np.full(T0, 1.0 / T0),
        jac=gradient,
        method="SLSQP",
        bounds=[(0, 1)] * T0,
        constraints={
            "type": "eq",
            "fun": lambda x: x.sum() - 1,
            "jac": lambda x: np.ones_like(x),
        },
        options={"ftol": 1e-12, "maxiter": 1000},
    )
    lam = np.clip(solution.x, 0, None)
    return lam / lam.sum()


def centred_risk(A: np.ndarray, b: np.ndarray, lam: np.ndarray) -> float:
    """Variance of the prediction error b - A lam over a pool (optimal
    intercept).
    """
    e = b - A @ lam
    return float(np.var(e))


def expand_to_months(lam: np.ndarray, widths: np.ndarray) -> np.ndarray:
    """Spread each bin's weight equally over its months (common monthly
    scale).
    """
    return np.repeat(lam / widths, widths)


def ess(w: np.ndarray) -> float:
    """1 / sum w^2: concentration of a weight vector (not a count of
    independent periods).
    """
    return float(1.0 / np.sum(w**2))


def weighted_dd(
    Y: np.ndarray,
    treated: np.ndarray,
    T0: int,
    omega: np.ndarray,
    lam: np.ndarray,
) -> float:
    """Weighted double difference for given control weights (in control
    order) and pre-period weights; post periods and treated units
    weighted equally.
    """
    tr = np.asarray(treated, bool)
    Yc, Yt = Y[~tr], Y[tr]
    # First contrast post and weighted pre outcomes among treated units.
    d_tr = Yt[:, T0:].mean() - Yt[:, :T0].mean(axis=0) @ lam
    # Then subtract the analogous change for the weighted control group.
    d_co = omega @ (Yc[:, T0:].mean(axis=1) - Yc[:, :T0] @ lam)
    return float(d_tr - d_co)
