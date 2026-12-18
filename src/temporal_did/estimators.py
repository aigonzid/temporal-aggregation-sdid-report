"""Estimators: SDID (Arkhangelsky et al. 2021) and panel DRDID
(Sant'Anna and Zhao 2020).

SDID
    Line-by-line port of the reference R package ``synthdid`` (functions
    ``synthdid_estimate``, ``sc.weight.fw``, ``fw.step``,
    ``sparsify_function``, ``collapsed.form`` and ``jackknife_se``),
    with the package defaults: zeta_omega = (N_tr T_post)^(1/4) *
    sigma_hat, zeta_lambda = 1e-6 * sigma_hat, sigma_hat = s.d. of first
    differences of control pre-treatment outcomes, min_decrease = 1e-5 *
    sigma_hat, 100 Frank-Wolfe iterations before and up to 10,000 after
    sparsification (weights <= max/4 set to zero). Standard errors use
    the jackknife of Algorithm 3 with the weights held fixed.

DRDID
    ``drdid_imp``: the "improved", locally efficient doubly robust DiD
    estimator for panel data (SZ 2020, Section 3.1; R
    ``DRDID::drdid_imp_panel``): logit propensity score fitted by
    inverse probability tilting (Graham, Pinto and Egel 2012), outcome
    regression for the control-group change fitted by weighted least
    squares with weights p/(1-p), Hajek-normalised weights, propensity
    trimming at 0.995 for controls, and the influence-function standard
    error (no estimation-effect terms are needed for this estimator).
    ``drdid_trad``: the "traditional" estimator (logit MLE + OLS, R
    ``DRDID::drdid_panel``) with its full influence function; used only
    to validate the shared machinery against an independent
    implementation.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from numba import njit
from scipy.special import expit

# --------------------------------------------------------------------
# Frank-Wolfe solver (port of synthdid::fw.step and
# synthdid::sc.weight.fw)
# --------------------------------------------------------------------


@njit(cache=True)
def _fw_step(A, x, b, eta):
    # Move towards the simplex vertex with the smallest gradient
    # component.
    Ax = A @ x
    half_grad = (Ax - b) @ A + eta * x
    i = np.argmin(half_grad)
    d_x = -x.copy()
    d_x[i] = 1.0 - x[i]
    if np.all(d_x == 0.0):
        return x
    d_err = A[:, i] - Ax
    # Exact line search, constrained to remain on the simplex.
    step = -(half_grad @ d_x) / (d_err @ d_err + eta * (d_x @ d_x))
    step = min(1.0, max(0.0, step))
    return x + step * d_x


@njit(cache=True)
def _sc_weight_fw(Y, zeta, intercept, lam0, min_decrease, max_iter):
    """Minimise zeta^2 ||lam||^2 + ||A lam - b||^2 / N0 over the
    simplex.

    ``Y`` is N0 x (T0 + 1); the last column is the target b. Returns the
    weights, the number of iterations run and the last objective
    decrease.
    """
    N0 = Y.shape[0]
    T0 = Y.shape[1] - 1
    Yc = Y.copy()
    # Centering removes the intercept from the constrained optimization.
    if intercept:
        for j in range(Y.shape[1]):
            Yc[:, j] = Y[:, j] - Y[:, j].mean()
    A = np.ascontiguousarray(Yc[:, :T0])
    b = np.ascontiguousarray(Yc[:, T0])
    # Multiply the objective by N0 to obtain the solver's ridge
    # coefficient.
    eta = N0 * zeta**2
    lam = lam0.copy()
    vals = np.empty(max_iter)
    t = 0
    last_dec = np.inf
    while t < max_iter:
        if t >= 2:
            last_dec = vals[t - 2] - vals[t - 1]
            if not last_dec > min_decrease**2:
                break
        lam = _fw_step(A, lam, b, eta)
        err = A @ lam - b
        vals[t] = zeta**2 * (lam @ lam) + (err @ err) / N0
        t += 1
    if t >= 2:
        last_dec = vals[t - 2] - vals[t - 1]
    return lam, t, last_dec


def _sparsify(v: np.ndarray) -> np.ndarray:
    v = v.copy()
    v[v <= v.max() / 4] = 0.0
    return v / v.sum()


def collapsed_form(Y: np.ndarray, N0: int, T0: int) -> np.ndarray:
    """(N0 + 1) x (T0 + 1) matrix: controls' post means in the last
    column, treated pre-period means in the last row
    (synthdid::collapsed.form).
    """
    top = np.column_stack([Y[:N0, :T0], Y[:N0, T0:].mean(axis=1)])
    bottom = np.append(Y[N0:, :T0].mean(axis=0), Y[N0:, T0:].mean())
    return np.vstack([top, bottom])


@dataclass
class SDIDResult:
    estimate: float
    omega: np.ndarray  # control unit weights (N0,)
    lam: np.ndarray  # pre-period weights (T0,)
    Y: np.ndarray  # outcome matrix, controls first
    N0: int
    T0: int
    zeta_omega: float
    zeta_lambda: float
    noise_level: float
    info: dict = field(default_factory=dict)

    @property
    def N1(self) -> int:
        return self.Y.shape[0] - self.N0


def sdid(
    Y: np.ndarray,
    treated: np.ndarray,
    T0: int,
    method: str = "sdid",
    max_iter: int = 10_000,
    max_iter_pre_sparsify: int = 100,
    min_decrease_factor: float = 1e-5,
    sparsify: bool = True,
    eta_omega: float | None = None,
) -> SDIDResult:
    """SDID, SC or DID estimate for a block design.

    Parameters
    ----------
    Y : ndarray
        N x T outcome matrix (any unit order).
    treated : ndarray
        Boolean indicator of treated units, length N.
    T0 : int
        Number of pre-treatment columns.
    method : str
        "sdid", "sc", "did", or a one-weight SDID decomposition.
    max_iter, max_iter_pre_sparsify : int
        Iteration limits for the second and first optimization passes.
    min_decrease_factor : float
        Stopping threshold multiplier, scaled by the noise estimate.
    sparsify : bool
        Whether to sparsify the first-pass solution and refit.
    eta_omega : float or None
        Unit-weight penalty multiplier; None uses the reference default.

    Returns
    -------
    SDIDResult
        ATT, unit and time weights, reordered outcomes and solver
        diagnostics.
    """
    # The reference implementation assumes controls precede treated
    # units.
    treated = np.asarray(treated, bool)
    order = np.concatenate([np.flatnonzero(~treated), np.flatnonzero(treated)])
    Yo = np.ascontiguousarray(Y[order], dtype=float)
    N, T = Yo.shape
    N0 = int((~treated).sum())
    N1, T1 = N - N0, T - T0
    if N1 < 1 or N0 < 2 or T0 < 2 or T1 < 1:
        raise ValueError("degenerate block design")

    # Reference SDID penalty scales: both use control pre-period first
    # differences.
    noise_level = float(np.std(np.diff(Yo[:N0, :T0], axis=1), ddof=1))
    min_dec = min_decrease_factor * noise_level
    eta_o = (N1 * T1) ** 0.25 if eta_omega is None else eta_omega
    zeta_omega = eta_o * noise_level
    zeta_lambda = 1e-6 * noise_level
    info: dict = {}
    Yc = collapsed_form(Yo, N0, T0)

    # DID is the special case with uniform weights in both dimensions.
    if method == "did":
        omega = np.full(N0, 1.0 / N0)
        lam = np.full(T0, 1.0 / T0)
    elif method in ("sdid_unit_only", "sdid_time_only"):
        # decomposition variants: one set of SDID weights, the other
        # uniform
        r = sdid(
            Y,
            treated,
            T0,
            "sdid",
            max_iter,
            max_iter_pre_sparsify,
            min_decrease_factor,
            sparsify,
            eta_omega,
        )
        if method == "sdid_unit_only":
            omega, lam = r.omega, np.full(T0, 1.0 / T0)
        else:
            omega, lam = np.full(N0, 1.0 / N0), r.lam
        info = dict(r.info)
    else:
        # Time weights: predict controls' post-treatment means from
        # their histories.
        if method == "sc":
            lam = np.zeros(T0)
        else:
            A_l = np.ascontiguousarray(Yc[:N0, :])
            lam, it1, _ = _sc_weight_fw(
                A_l,
                zeta_lambda,
                True,
                np.full(T0, 1.0 / T0),
                min_dec,
                max_iter_pre_sparsify,
            )
            it2 = 0
            dec2 = np.nan
            if sparsify:
                lam, it2, dec2 = _sc_weight_fw(
                    A_l, zeta_lambda, True, _sparsify(lam), min_dec, max_iter
                )
            info.update(
                lambda_iter=it1 + it2,
                lambda_hit_max=bool(it2 >= max_iter),
                lambda_last_decrease=dec2,
            )
        # Unit weights: match the treated mean trajectory before
        # adoption.
        A_o = np.ascontiguousarray(
            Yc[:, :T0].T
        )  # T0 x (N0 + 1), last column = treated mean
        if method == "sc":
            z_o, intercept = 1e-6 * noise_level, False
        else:
            z_o, intercept = zeta_omega, True
        omega, it1, _ = _sc_weight_fw(
            A_o,
            z_o,
            intercept,
            np.full(N0, 1.0 / N0),
            min_dec,
            max_iter_pre_sparsify,
        )
        it2 = 0
        dec2 = np.nan
        if sparsify:
            omega, it2, dec2 = _sc_weight_fw(
                A_o, z_o, intercept, _sparsify(omega), min_dec, max_iter
            )
        info.update(
            omega_iter=it1 + it2,
            omega_hit_max=bool(it2 >= max_iter),
            omega_last_decrease=dec2,
        )
        if method == "sc":
            zeta_omega = z_o

    # A signed weighted contrast: treated minus controls, post minus
    # pre.
    w_unit = np.concatenate([-omega, np.full(N1, 1.0 / N1)])
    w_time = np.concatenate([-lam, np.full(T1, 1.0 / T1)])
    est = float(w_unit @ Yo @ w_time)
    return SDIDResult(
        est, omega, lam, Yo, N0, T0, zeta_omega, zeta_lambda, noise_level, info
    )


def sdid_jackknife_se(res: SDIDResult) -> float:
    """Jackknife SE with fixed weights (Algorithm 3;
    synthdid::jackknife_se).

    Leaving out a control renormalises the remaining unit weights;
    leaving out a treated unit removes it from the treated mean. Closed
    form, O(N T).
    """
    Y, N0, T0 = res.Y, res.N0, res.T0
    N1 = res.N1
    if N1 < 2 or np.count_nonzero(res.omega) < 2:
        return np.nan  # synthdid returns NA in these cases
    T1 = Y.shape[1] - T0
    w_time = np.concatenate([-res.lam, np.full(T1, 1.0 / T1)])
    delta = Y @ w_time  # unit-level weighted differences
    d_co, d_tr = delta[:N0], delta[N0:]
    om = res.omega
    tr_mean = d_tr.mean()
    co_wmean = om @ d_co
    est = []
    # leave out a control j: weights renormalised over the remaining
    # controls
    for j in range(N0):
        rem = 1.0 - om[j]
        if rem <= 0:
            est.append(np.nan)
            continue
        est.append(tr_mean - (co_wmean - om[j] * d_co[j]) / rem)
    # leave out a treated unit
    tot = d_tr.sum()
    est.extend(((tot - d_tr) / (N1 - 1)) - co_wmean)
    # The jackknife variance uses the dispersion of leave-one-unit-out
    # estimates.
    est = np.asarray(est)
    est = est[~np.isnan(est)]
    n = len(est)
    return float(np.sqrt((n - 1) / n * ((est - est.mean()) ** 2).sum()))


def sdid_placebo_se(
    Y: np.ndarray,
    treated: np.ndarray,
    T0: int,
    reps: int,
    rng: np.random.Generator,
    method: str = "sdid",
) -> float:
    """Placebo variance estimator (Algorithm 4), used for the Prop. 99
    benchmark.
    """
    Yco = Y[~np.asarray(treated, bool)]
    N0 = Yco.shape[0]
    N1 = int(np.asarray(treated, bool).sum())
    vals = []
    for _ in range(reps):
        fake = np.zeros(N0, bool)
        fake[rng.choice(N0, N1, replace=False)] = True
        vals.append(sdid(Yco, fake, T0, method=method).estimate)
    return float(np.sqrt((len(vals) - 1) / len(vals)) * np.std(vals, ddof=1))


def sdid_diagnostics(res: SDIDResult, bin_centres_before: np.ndarray) -> dict:
    """Weight-concentration and fit diagnostics.

    ``bin_centres_before``: for each pre-period bin, the distance in
    months between its centre and the adoption date.
    """
    Y, N0, T0 = res.Y, res.N0, res.T0
    synth = res.omega @ Y[:N0, :T0]
    tr = Y[N0:, :T0].mean(axis=0)
    gap = tr - synth
    out = {
        "zeta_omega": res.zeta_omega,
        "noise_level": res.noise_level,
        "omega_eff_n": 1.0 / np.sum(res.omega**2),
        "omega_max": res.omega.max(),
        "lambda_eff_n": 1.0 / np.sum(res.lam**2)
        if res.lam.sum() > 0
        else np.nan,
        "lambda_mean_lag": float(res.lam @ bin_centres_before),
        "lambda_last12": float(res.lam[bin_centres_before < 12].sum()),
        "pre_fit_rmse": float(np.sqrt(np.mean((gap - gap.mean()) ** 2))),
    }
    out.update({k: v for k, v in res.info.items()})
    return out


def residualize_on_covariates(
    Y: np.ndarray, X: np.ndarray, treated: np.ndarray
) -> np.ndarray:
    """Covariate adjustment for SDID (Arkhangelsky et al. 2021, footnote
    4).

    For every period t, regress Y_t on (1, X) among control units and
    subtract X_i' beta_hat_t from all units. The intercept is not
    removed (it is a common time effect). Because OLS is linear in the
    outcome and the design (1, X) is the same in every period,
    residualising bin means equals taking bin means of residualised
    months: the operation commutes with temporal aggregation.
    """
    treated = np.asarray(treated, bool)
    Z = np.column_stack([np.ones(len(treated)), X])
    Zc = Z[~treated]
    B = np.linalg.lstsq(Zc, Y[~treated], rcond=None)[0]  # (1 + p) x T
    return Y - Z[:, 1:] @ B[1:]


# --------------------------------------------------------------------
# Propensity scores
# --------------------------------------------------------------------


def _logit_mle(
    D: np.ndarray, Z: np.ndarray, tol: float = 1e-12, max_iter: int = 100
) -> np.ndarray:
    """Logit coefficients by Newton-Raphson (IRLS)."""
    g = np.zeros(Z.shape[1])
    for _ in range(max_iter):
        p = expit(Z @ g)
        grad = Z.T @ (D - p)
        H = (Z * (p * (1 - p))[:, None]).T @ Z
        step = np.linalg.solve(H, grad)
        g = g + step
        if np.max(np.abs(step)) < tol:
            break
    return g


def ipt_pscore(
    D: np.ndarray, Z: np.ndarray, tol: float = 1e-8, max_iter: int = 200
) -> tuple[np.ndarray, np.ndarray, bool]:
    """Inverse probability tilting for the ATT (Graham, Pinto and Egel
    2012).

    Minimises  -mean(D * Z g - (1 - D) * exp(Z g))  (R DRDID
    ``loss.ps.cal``) by a damped Newton method started at the logit MLE.
    At the solution the odds-weighted controls reproduce the treated
    covariate sums exactly. Convergence: max absolute gradient below
    ``tol``. Returns (pscore, gamma, converged).
    """
    D = np.asarray(D, bool)
    n = len(D)
    Zt_sum = Z[D].sum(axis=0)
    Zc = Z[~D]

    def loss(gam):
        with np.errstate(over="ignore"):
            v = (-(Zt_sum @ gam) + np.exp(Zc @ gam).sum()) / n
        return v if np.isfinite(v) else np.inf  # rejected by the line search

    # The objective is strictly convex, so the starting value only
    # affects the path: use the logit MLE (as R DRDID does) unless the
    # intercept-only point, whose index is log(N1/N0) for every unit,
    # has a lower loss (this guards against quasi-separation in the
    # logit fit).
    g0 = np.zeros(Z.shape[1])
    g0[0] = np.log(D.sum() / (~D).sum())
    with np.errstate(all="ignore"):
        g1 = _logit_mle(D.astype(float), Z)
    g = g1 if (np.all(np.isfinite(g1)) and loss(g1) <= loss(g0)) else g0
    converged = False
    for _ in range(max_iter):
        with np.errstate(over="ignore", invalid="ignore"):
            e = np.exp(
                Zc @ g
            )  # controls only; treated units never exponentiated
            grad = (-Zt_sum + e @ Zc) / n
        if not np.all(np.isfinite(grad)):
            break  # diverging: reported as not converged
        if np.max(np.abs(grad)) < tol:
            converged = True
            break
        with np.errstate(over="ignore", invalid="ignore"):
            H = (Zc * e[:, None]).T @ Zc / n
        try:
            step = -np.linalg.solve(H, grad)
        except np.linalg.LinAlgError:
            step = -np.linalg.lstsq(H, grad, rcond=None)[0]
        if not np.all(np.isfinite(step)):
            break  # diverging: reported as not converged
        f0, s = loss(g), 1.0
        while (
            loss(g + s * step)
            > f0 + 1e-4 * s * (grad @ step) + 1e-14 * abs(f0)
            and s > 1e-10
        ):
            s *= 0.5
        g = g + s * step
    return expit(Z @ g), g, converged


# --------------------------------------------------------------------
# DRDID
# --------------------------------------------------------------------


@dataclass
class DRDIDResult:
    estimate: float
    se: float
    influence: np.ndarray
    info: dict = field(default_factory=dict)


def _with_intercept(X: np.ndarray | None, n: int) -> np.ndarray:
    if X is None or np.size(X) == 0:
        return np.ones((n, 1))
    X = np.asarray(X, float).reshape(n, -1)
    return np.column_stack([np.ones(n), X])


def drdid_imp(
    dy: np.ndarray,
    D: np.ndarray,
    X: np.ndarray | None = None,
    pscore: tuple | None = None,
    trim_level: float = 0.995,
) -> DRDIDResult:
    """Improved locally efficient DR DiD for panel data (SZ 2020;
    drdid_imp_panel).

    ``dy`` is the unit-level change in outcomes between the post and pre
    summaries. ``pscore`` may pass a precomputed ``ipt_pscore`` result
    for the same D and X.
    """
    D = np.asarray(D, bool)
    n = len(D)
    Z = _with_intercept(X, n)
    ps, _, conv = pscore if pscore is not None else ipt_pscore(D, Z)
    if not conv:
        # The IPT objective is unbounded when odds-weighted controls
        # cannot reproduce the treated covariate means (an overlap
        # failure); the estimator then does not exist and is recorded as
        # failed.
        raise FloatingPointError("IPT propensity score did not converge")
    ps = np.minimum(ps, 1 - 1e-6)
    trim = np.ones(n, bool)
    trim[~D] = ps[~D] < trim_level
    Df = D.astype(float)
    # weighted least squares on controls with weights p / (1 - p)
    w_or = trim * (1 - Df) * ps / (1 - ps)
    Zw = Z * w_or[:, None]
    beta = np.linalg.solve(Zw.T @ Z, Zw.T @ dy)
    out_delta = Z @ beta
    w_treat = trim * Df
    w_cont = trim * ps * (1 - Df) / (1 - ps)
    att_treat = w_treat * (dy - out_delta)
    att_cont = w_cont * (dy - out_delta)
    # Hajek-normalized residualized changes give the doubly robust ATT.
    eta_treat = att_treat.mean() / w_treat.mean()
    eta_cont = att_cont.mean() / w_cont.mean()
    att = eta_treat - eta_cont
    # Influence-function variance for the improved estimator.
    inf_treat = (att_treat - w_treat * eta_treat) / w_treat.mean()
    inf_cont = (att_cont - w_cont * eta_cont) / w_cont.mean()
    inf = inf_treat - inf_cont
    se = float(np.std(inf, ddof=1) / np.sqrt(n))
    return DRDIDResult(
        float(att),
        se,
        inf,
        {
            "ipt_converged": conv,
            "n_trimmed": int((~trim).sum()),
            "ps_max_control": float(ps[~D].max()),
        },
    )


def drdid_trad(
    dy: np.ndarray,
    D: np.ndarray,
    X: np.ndarray | None = None,
    trim_level: float = 0.995,
) -> DRDIDResult:
    """Traditional DR DiD for panel data (SZ 2020 eq. 3.1;
    DRDID::drdid_panel).
    """
    D = np.asarray(D, bool)
    n = len(D)
    Z = _with_intercept(X, n)
    Df = D.astype(float)
    g = _logit_mle(Df, Z)
    ps = np.minimum(expit(Z @ g), 1 - 1e-6)
    trim = np.ones(n, bool)
    trim[~D] = ps[~D] < trim_level
    ctrl = ~D
    beta = np.linalg.lstsq(Z[ctrl], dy[ctrl], rcond=None)[0]
    out_delta = Z @ beta
    w_treat = trim * Df
    w_cont = trim * ps * (1 - Df) / (1 - ps)
    att_treat = w_treat * (dy - out_delta)
    att_cont = w_cont * (dy - out_delta)
    eta_treat = att_treat.mean() / w_treat.mean()
    eta_cont = att_cont.mean() / w_cont.mean()
    att = eta_treat - eta_cont
    # influence function, following DRDID::drdid_panel
    w_ols = 1 - Df
    XpX_inv = np.linalg.inv((Z * w_ols[:, None]).T @ Z / n)
    asy_wols = (Z * (w_ols * (dy - out_delta))[:, None]) @ XpX_inv
    score_ps = Z * (Df - ps)[:, None]
    H_ps = np.linalg.inv((Z * (ps * (1 - ps))[:, None]).T @ Z) * n
    asy_ps = score_ps @ H_ps
    inf_treat_1 = att_treat - w_treat * eta_treat
    M1 = np.mean(w_treat[:, None] * Z, axis=0)
    inf_treat = (inf_treat_1 - asy_wols @ M1) / w_treat.mean()
    inf_cont_1 = att_cont - w_cont * eta_cont
    M2 = np.mean((w_cont * (dy - out_delta - eta_cont))[:, None] * Z, axis=0)
    M3 = np.mean(w_cont[:, None] * Z, axis=0)
    inf_cont = (inf_cont_1 + asy_ps @ M2 - asy_wols @ M3) / w_cont.mean()
    inf = inf_treat - inf_cont
    se = float(np.std(inf, ddof=1) / np.sqrt(n))
    return DRDIDResult(float(att), se, inf, {})
