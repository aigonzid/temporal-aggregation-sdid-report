"""Monthly data-generating process for the temporal-aggregation
experiments.

Untreated potential outcomes (monthly, t = 0, ..., T - 1):

    Y_it(0) = alpha_i + gamma_t + X_i' beta_t + lambda_i' f_t
              + a_i s_{m(t)} + u_it + nu_it

* ``alpha_i`` persistent unit level (depends on X and on an unobserved
  part)
* ``gamma_t`` common time effects: linear trend, common seasonality and
  a common AR(1) shock
* ``X_i' beta_t`` covariate-specific linear trends (beta_t = b * t / 12)
* ``lambda_i' f_t`` interactive component; loadings depend on X plus
  noise, factors are stationary AR(1) series common to all units
* ``a_i s_m`` unit-specific amplitude of a common seasonal profile
* ``u_it`` idiosyncratic stationary AR(1) component (the "persistent
  shock"; persistence rho_u, stationary s.d. sd_u)
* ``nu_it`` transitory i.i.d. noise (s.d. sd_nu)

In the baseline designs, treatment is assigned through a logit in X and
the unobserved part of alpha_i. Conditional parallel trends given X
holds in these designs. UA and UB additionally select on the
idiosyncratic component of the first factor loading, violating
conditional parallel trends within a realized common factor path.
Assignment does not depend on u, nu or post-treatment shocks.

Treated outcomes add a homogeneous effect path tau_k, k = 1, 2, ...
months since adoption, either constant or rising linearly over
``ramp_months``.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field, replace
from functools import lru_cache

import numpy as np
from scipy.optimize import brentq
from scipy.special import expit


@dataclass(frozen=True)
class DGPParams:
    """All parameters of the monthly DGP. Units: outcome per month."""

    n_units: int = 100
    n_months: int = 96
    adoption_month: int = 60  # 0-indexed first treated month (Jan of year 6)
    horizon: int = 36  # post-treatment months defining the target ATT

    # treatment assignment: logit(p) = pi0 + ps_coef'X + ps_alpha *
    # eps_alpha
    treated_share: float = 0.25
    ps_coef: tuple[float, float] = (0.75, 0.75)
    ps_alpha: float = 0.5
    ps_loading: float = (
        0.0  # selection on the idiosyncratic part of the first factor loading
    )
    min_treated: int = 10

    # unit levels
    alpha_mean: float = 10.0
    alpha_x: tuple[float, float] = (1.0, 0.5)
    alpha_sd: float = 1.0

    # Shared time shocks and covariate trends.
    common_trend: float = 0.01
    common_season_amp: float = 0.5
    common_ar_rho: float = 0.8
    common_ar_sd: float = 0.3

    # covariate-specific trends, per year of calendar time
    beta_trend: tuple[float, float] = (0.10, 0.10)

    # interactive component: lambda_i = G X_i + loading_sd * xi_i
    factor_rho: tuple[float, float] = (0.98, 0.90)
    factor_sd: tuple[float, float] = (1.0, 1.0)
    loading_g: tuple[tuple[float, float], tuple[float, float]] = (
        (0.3, 0.3),
        (0.3, -0.3),
    )
    loading_sd: float = 0.5

    # seasonality: s_m = season_amp * cos(2 pi (m - 6) / 12); a_i ~ N(1,
    # het^2)
    season_amp: float = 1.0
    season_het_sd: float = 0.3

    # idiosyncratic components
    rho_u: float = 0.9
    sd_u: float = 1.0
    sd_nu: float = 0.5

    # treatment effect
    tau: float = -1.0
    effect_profile: str = "constant"  # "constant" or "gradual"
    ramp_months: int = 12

    def to_dict(self) -> dict:
        return asdict(self)

    def with_(self, **kwargs) -> "DGPParams":
        return replace(self, **kwargs)


@dataclass
class PanelData:
    """One simulated monthly panel."""

    Y: np.ndarray  # observed outcomes, N x T
    Y0: np.ndarray  # untreated potential outcomes, N x T
    D: np.ndarray  # treatment group indicator, bool (N,)
    X: np.ndarray  # covariates, N x 2
    tau_path: (
        np.ndarray
    )  # effect on the treated by calendar month (T,), 0 before adoption
    adoption_month: int
    components: dict = field(default_factory=dict)
    n_assignment_draws: int = 1

    @property
    def n_treated(self) -> int:
        return int(self.D.sum())


def effect_path(params: DGPParams) -> np.ndarray:
    """Homogeneous treatment effect by calendar month (zero before
    adoption).
    """
    T, t0 = params.n_months, params.adoption_month
    k = np.arange(T) - t0 + 1  # months since adoption, 1 = first treated month
    path = np.zeros(T)
    post = k >= 1
    if params.effect_profile == "constant":
        path[post] = params.tau
    elif params.effect_profile == "gradual":
        path[post] = params.tau * np.minimum(k[post] / params.ramp_months, 1.0)
    else:
        raise ValueError(f"unknown effect profile {params.effect_profile!r}")
    return path


def true_att(params: DGPParams, months: np.ndarray | None = None) -> float:
    """ATT averaged over the given calendar months (default: target
    horizon).
    """
    path = effect_path(params)
    if months is None:
        months = np.arange(
            params.adoption_month, params.adoption_month + params.horizon
        )
    return float(path[np.asarray(months)].mean())


def seasonal_profile(params: DGPParams) -> np.ndarray:
    m = np.arange(12)
    return params.season_amp * np.cos(2 * np.pi * (m - 6) / 12)


def _stationary_ar1(
    rng: np.random.Generator, n: int, T: int, rho: float, sd: float
) -> np.ndarray:
    """n independent stationary AR(1) series of length T with marginal
    s.d. ``sd``.
    """
    out = np.empty((n, T))
    innov_sd = sd * np.sqrt(1.0 - rho**2)
    out[:, 0] = rng.normal(0.0, sd, n)
    eps = rng.normal(0.0, innov_sd, (n, T))
    for t in range(1, T):
        out[:, t] = rho * out[:, t - 1] + eps[:, t]
    return out


@lru_cache(maxsize=64)
def _calibrated_intercept(
    ps_coef: tuple, ps_alpha: float, share: float, ps_loading: float = 0.0
) -> float:
    """Intercept for E[p(X)] = share, fitted on a fixed large draw."""
    rng = np.random.default_rng(20261114)
    n = 400_000
    x1 = rng.normal(size=n)
    x2 = rng.binomial(1, 0.5, n)
    ea = rng.normal(size=n)
    xl = rng.normal(size=n)  # drawn last: leaves the other draws unchanged
    index = ps_coef[0] * x1 + ps_coef[1] * x2 + ps_alpha * ea + ps_loading * xl
    return brentq(lambda c: expit(c + index).mean() - share, -10, 10)


def propensity(
    params: DGPParams,
    X: np.ndarray,
    eps_alpha: np.ndarray,
    xi1: np.ndarray | None = None,
) -> np.ndarray:
    c = _calibrated_intercept(
        tuple(params.ps_coef),
        params.ps_alpha,
        params.treated_share,
        params.ps_loading,
    )
    idx = c + X @ np.asarray(params.ps_coef) + params.ps_alpha * eps_alpha
    if params.ps_loading:
        idx = idx + params.ps_loading * xi1
    return expit(idx)


def simulate_panel(params: DGPParams, rng: np.random.Generator) -> PanelData:
    """Draw one monthly panel. All randomness comes from ``rng``."""
    N, T = params.n_units, params.n_months
    t = np.arange(T)
    month = t % 12

    # 1. Unit characteristics (fixed over time).
    X = np.column_stack(
        [rng.normal(size=N), rng.binomial(1, 0.5, N).astype(float)]
    )
    eps_alpha = rng.normal(size=N)
    alpha = (
        params.alpha_mean
        + X @ np.asarray(params.alpha_x)
        + params.alpha_sd * eps_alpha
    )
    G = np.asarray(params.loading_g)  # factors x covariates
    xi = rng.normal(size=(N, len(params.factor_rho)))
    loadings = X @ G.T + params.loading_sd * xi
    a_i = 1.0 + params.season_het_sd * rng.normal(size=N)

    # 2. Assign treatment once per unit. Redraw if either group is too
    # small.
    p = propensity(params, X, eps_alpha, xi[:, 0])
    draws = 0
    while True:
        draws += 1
        D = rng.random(N) < p
        if params.min_treated <= D.sum() <= N - params.min_treated:
            break

    # 3. Draw common time shocks, covariate trends and latent factor
    # paths.
    s = seasonal_profile(params)
    common_ar = _stationary_ar1(
        rng, 1, T, params.common_ar_rho, params.common_ar_sd
    )[0]
    gamma = (
        params.common_trend * t
        + params.common_season_amp * np.cos(2 * np.pi * (month - 6) / 12)
        + common_ar
    )
    beta_t = np.outer(np.asarray(params.beta_trend), t / 12.0)  # 2 x T
    factors = np.vstack(
        [
            _stationary_ar1(rng, 1, T, r, sd)[0]
            for r, sd in zip(params.factor_rho, params.factor_sd)
        ]
    )  # r x T

    # 4. Separate persistent shocks (u) from transitory white noise
    # (nu).
    u = _stationary_ar1(rng, N, T, params.rho_u, params.sd_u)
    nu = params.sd_nu * rng.normal(size=(N, T))

    # 5. Assemble Y(0) using the same terms as the DGP equation in the
    # paper.
    comp = {
        "alpha": alpha[:, None] * np.ones((1, T)),
        "gamma": np.ones((N, 1)) * gamma[None, :],
        "xbeta": X @ beta_t,
        "factor": loadings @ factors,
        "season": a_i[:, None] * s[month][None, :],
        "u": u,
        "nu": nu,
    }
    # Retain this summation order for the reference simulations.
    Y0 = sum(comp.values())
    # Add the treatment effect only to treated units, from adoption
    # onward.
    tau_path = effect_path(params)
    Y = Y0 + D[:, None] * tau_path[None, :]
    comp.update(
        {
            "loadings": loadings,
            "factors": factors,
            "a_i": a_i,
            "eps_alpha": eps_alpha,
            "pscore": p,
            "gamma_t": gamma,
            "beta_t": beta_t,
        }
    )
    return PanelData(
        Y=Y,
        Y0=Y0,
        D=D,
        X=X,
        tau_path=tau_path,
        adoption_month=params.adoption_month,
        components=comp,
        n_assignment_draws=draws,
    )


def draw_control_pool(
    params: DGPParams, data: PanelData, rng: np.random.Generator, n: int
) -> tuple[np.ndarray, np.ndarray]:
    """Untreated outcomes (n x T) of additional never-treated units.

    The units share the replication's common series (gamma_t, beta_t,
    factors and seasonal profile) and are drawn from the control
    population: unit-level characteristics are drawn as in
    ``simulate_panel`` and only units assigned to control are kept. Used
    only to approximate population-optimal weights for evaluation;
    ``rng`` is a separate stream, so the panel itself is unchanged.
    Returns (Y0 pool, X pool).
    """
    T = params.n_months
    month = np.arange(T) % 12
    comp = data.components
    G = np.asarray(params.loading_g)
    s = seasonal_profile(params)
    ys, xs, got = [], [], 0
    # Sample new units until the requested number of never-treated units
    # is reached.
    while got < n:
        m = 2 * n
        X = np.column_stack(
            [rng.normal(size=m), rng.binomial(1, 0.5, m).astype(float)]
        )
        ea = rng.normal(size=m)
        xi = rng.normal(size=(m, len(params.factor_rho)))
        p = propensity(params, X, ea, xi[:, 0])
        keep = rng.random(m) >= p
        X, ea, xi = X[keep], ea[keep], xi[keep]
        k = len(X)
        alpha = (
            params.alpha_mean
            + X @ np.asarray(params.alpha_x)
            + params.alpha_sd * ea
        )
        loadings = X @ G.T + params.loading_sd * xi
        a_i = 1.0 + params.season_het_sd * rng.normal(size=k)
        u = _stationary_ar1(rng, k, T, params.rho_u, params.sd_u)
        nu = params.sd_nu * rng.normal(size=(k, T))
        # Use the original panel's common time effects and factor paths.
        Y0 = (
            alpha[:, None]
            + comp["gamma_t"][None, :]
            + X @ comp["beta_t"]
            + loadings @ comp["factors"]
            + a_i[:, None] * s[month][None, :]
            + u
            + nu
        )
        ys.append(Y0)
        xs.append(X)
        got += k
    return np.vstack(ys)[:n], np.vstack(xs)[:n]
