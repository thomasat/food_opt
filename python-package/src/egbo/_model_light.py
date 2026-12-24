"""_engine.py without PyTorch: NumPy and SciPy only, for a browser.

The default model and score of _model.py, written out: a Gaussian process
with one length scale per variable, BoTorch's priors and log noisy expected
improvement (Ament et al. 2023), whose numbers test_light.py holds to
PyTorch's. The random draws differ, so the suggestions are as good as
PyTorch's, not the same."""
from __future__ import annotations

import math
import warnings

import numpy as np
from scipy.linalg import cho_solve, null_space, solve_triangular
from scipy.optimize import linprog, minimize
from scipy.special import expit, ndtri
from scipy.stats import qmc

from egbo._start import FEASIBLE_SAMPLE_DRAWS

NAME = "light"

SMOOTH = 1e-6           # BoTorch's tau: how softly "better than the best" turns
JITTER = 1e-8
RESTARTS, RAW_SAMPLES = 10, 512
TIE_RTOL, TIE_DECIMALS = 1e-4, 3        # as _model.pick_restart


class INFEASIBLE(ValueError):
    """No formulation meets the limits."""


ERRORS = (INFEASIBLE, np.linalg.LinAlgError)


def sobol(size, dim, seed, skip, fixed):
    """`size` points of one scrambled Sobol sequence, after the first `skip`."""
    points = qmc.Sobol(dim, scramble=True, seed=seed)
    if skip > 0:
        points.fast_forward(skip)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")     # "not a power of 2"
        pool = points.random(size)
    for column, z in fixed.items():
        pool[:, column] = z
    return pool


class Frame:
    """The searched part of the [0, 1] frame and the limits on it: fixed
    columns are taken out, A @ z >= b and E @ z == e over the rest."""

    def __init__(self, dim, constraints, fixed, equalities=()):
        self.base = np.zeros(dim)
        for column, z in fixed.items():
            self.base[column] = z
        self.free = [i for i in range(dim) if i not in fixed]
        self.A, self.b = self._rows(constraints)
        self.E, self.e = self._rows(equalities)

    def _rows(self, constraints):
        rows = np.zeros((len(constraints), len(self.base)))
        bounds = np.array([bound for _, _, bound in constraints], dtype=float)
        for row, (columns, coeffs, _) in zip(rows, constraints):
            np.add.at(row, np.asarray(columns), np.asarray(coeffs, dtype=float))
        bounds = bounds - rows @ self.base
        rows = rows[:, self.free]
        keep = np.abs(rows).sum(1) > 1e-12
        # A limit on fixed columns only is a number: it holds or it does not.
        if (bounds[~keep] > 1e-6).any():
            raise INFEASIBLE("No formulation meets the limits")
        return rows[keep], bounds[keep]

    def full(self, Z):
        out = np.tile(self.base, (len(Z), 1))
        out[:, self.free] = Z
        return out

    def broken(self, z):
        """How far `z` is outside the limits, at worst."""
        return max([0.0, *(self.b - self.A @ z), *np.abs(self.E @ z - self.e)])


def polytope(frame, n, rng, progress=lambda part: None):
    """`n` points inside the frame's limits: many short hit-and-run chains,
    stepping along random directions and along lines between corners."""
    A, b, E, e, d = frame.A, frame.b, frame.E, frame.e, len(frame.free)
    G = np.vstack([-A, np.eye(d), -np.eye(d)])
    h = np.r_[-b, np.ones(d), np.zeros(d)]
    corners = []
    for _ in range(4 * d + 4):
        found = linprog(rng.normal(size=d), A_ub=-A if len(A) else None,
                        b_ub=-b if len(A) else None, A_eq=E if len(E) else None,
                        b_eq=e if len(E) else None, bounds=[(0, 1)] * d,
                        method="highs")
        if found.status != 0:
            raise INFEASIBLE("No formulation meets the limits")
        corners.append(found.x)
    corners = np.array(corners)
    along = null_space(E) if len(E) else np.eye(d)     # moves that keep E @ z
    chains, burn, gap = 128, 300, 40
    x = rng.dirichlet(np.ones(len(corners)), chains) @ corners
    out, turns = [], burn + gap * math.ceil(n / chains)
    for turn in range(turns):
        if turn % 50 == 0:
            progress(turn / turns)
        i, j = rng.integers(len(corners), size=(2, chains))
        anywhere = rng.normal(size=(chains, along.shape[1])) @ along.T
        D = np.where(rng.random(chains)[:, None] < .5,
                     corners[i] - corners[j], anywhere)
        rate, room = D @ G.T, np.maximum(h - x @ G.T, 0)
        with np.errstate(divide="ignore", invalid="ignore"):
            reach = room / rate
        high = np.where(rate > 1e-12, reach, np.inf).min(1)
        low = np.where(rate < -1e-12, reach, -np.inf).max(1)
        ok = np.isfinite(high) & np.isfinite(low)
        low, high = np.where(ok, low, 0), np.where(ok, high, 0)
        x = x + (low + rng.random(chains) * (high - low))[:, None] * D
        if turn >= burn and (turn - burn) % gap == gap - 1:
            out.append(np.clip(x, 0, 1))
    return np.vstack(out)[:n]


def inside(n, dim, constraints, fixed, seed, equalities=()):
    """FEASIBLE_SAMPLE_DRAWS * n points inside the limits."""
    frame = Frame(dim, constraints, fixed, equalities)
    return frame.full(polytope(frame, FEASIBLE_SAMPLE_DRAWS * n,
                               np.random.default_rng(seed)))


# ------------------------------------------------------------------ the model


def _sq_dist(A, B, scales):
    A, B = A / scales, B / scales
    return np.maximum((A ** 2).sum(1)[:, None] + (B ** 2).sum(1)[None]
                      - 2 * A @ B.T, 0)


def _cholesky(K):
    for jitter in (0, 1e-8, 1e-7, 1e-6, 1e-5, 1e-4):
        try:
            return np.linalg.cholesky(K + jitter * np.eye(len(K)))
        except np.linalg.LinAlgError:
            continue
    raise np.linalg.LinAlgError("not positive definite")


def _log_normal(v, mean, sd):
    """Log density of a log-normal at `v`, and its slope."""
    z = (np.log(v) - mean) / sd
    return (-np.log(v) - math.log(sd * math.sqrt(2 * math.pi)) - .5 * z ** 2,
            -(1 + z / sd) / v)


def _scale_prior(dim):
    return math.sqrt(2) + .5 * math.log(dim), math.sqrt(3)


def misfit(theta, X, y):
    """What the fit minimizes: -(log likelihood + log priors) / n, and its
    slope. theta is [noise, mean, a length scale per variable]."""
    n, dim = X.shape
    noise, mean, scales = theta[0], theta[1], theta[2:]
    K = np.exp(-.5 * _sq_dist(X, X, scales))
    L = _cholesky(K + noise * np.eye(n))
    off = y - mean
    weights = cho_solve((L, True), off)
    inverse = cho_solve((L, True), np.eye(n))
    value = (-.5 * off @ weights - np.log(np.diag(L)).sum()
             - .5 * n * math.log(2 * math.pi))
    M = np.outer(weights, weights) - inverse
    MK = M * K
    slope = np.empty_like(theta)
    slope[0], slope[1] = .5 * np.trace(M), weights.sum()
    for k in range(dim):
        gaps = (X[:, k, None] - X[None, :, k]) ** 2
        slope[2 + k] = .5 * (MK * gaps).sum() / scales[k] ** 3
    prior, prior_slope = _log_normal(noise, -4., 1.)
    scale_prior, scale_slope = _log_normal(scales, *_scale_prior(dim))
    slope[0] += prior_slope
    slope[2:] += scale_slope
    return -(value + prior + scale_prior.sum()) / n, -slope / n


class Fit:
    """The fitted model of scores Y at points X of the [0, 1] frame."""

    def __init__(self, X, Y, seed=0, theta=None):
        dim = X.shape[1]
        self.X = X
        self.middle, self.spread = Y.mean(), Y.std(ddof=1) if len(Y) > 1 else 0.
        if not self.spread > 1e-8:          # Standardize's floor
            self.spread = 1.
        y = (Y - self.middle) / self.spread
        if theta is None:
            rng = np.random.default_rng(seed)
            mean, sd = _scale_prior(dim)
            start = np.r_[math.exp(-5), 0., np.full(dim, math.exp(mean - 3))]
            for _ in range(5):
                found = minimize(
                    misfit, start, (X, y), jac=True, method="L-BFGS-B",
                    bounds=[(1e-4, None), (None, None)] + [(.025, None)] * dim)
                if found.success:
                    break
                start = np.r_[
                    max(1e-4, math.exp(rng.normal(-4, 1))), 0.,
                    np.maximum(.025, np.exp(rng.normal(mean, sd, dim)))]
            theta = found.x
        self.theta, self.mean, self.scales = theta, theta[1], theta[2:]
        self.L = _cholesky(self.kernel(X, X) + theta[0] * np.eye(len(X)))
        self.weights = cho_solve((self.L, True), y - self.mean)

    def kernel(self, A, B):
        return np.exp(-.5 * _sq_dist(A, B, self.scales))

    def posterior(self, A):
        """Mean and covariance at A, in the scores' own units."""
        k = self.kernel(A, self.X)
        v = solve_triangular(self.L, k.T, lower=True)
        return (self.middle + self.spread * (self.mean + k @ self.weights),
                self.spread ** 2 * (self.kernel(A, A) - v.T @ v))


def _normals(n, dim, seed):
    draws = qmc.Sobol(dim, scramble=True, seed=seed).random(n)
    return ndtri(np.clip(draws, 1e-10, 1 - 1e-10))


class LogNEI:
    """Log noisy expected improvement of one more point over `baseline`.
    `draws` is (samples, len(baseline) + 1) standard normals."""

    def __init__(self, fit, baseline, draws):
        self.fit, self.baseline = fit, baseline
        mean, cov = fit.posterior(baseline)
        self.Lb = _cholesky(cov)
        self.old, self.new = draws[:, :-1], draws[:, -1]
        self.best = (mean + self.old @ self.Lb.T).max(1)
        self.solved = cho_solve((fit.L, True), fit.kernel(fit.X, baseline))

    def values(self, A):
        fit, var = self.fit, self.fit.spread ** 2
        kx, kb = fit.kernel(A, fit.X), fit.kernel(A, self.baseline)
        mean = fit.middle + fit.spread * (fit.mean + kx @ fit.weights)
        v = solve_triangular(fit.L, kx.T, lower=True)
        a = solve_triangular(self.Lb, var * (kb - kx @ self.solved).T, lower=True)
        sd = np.sqrt(np.maximum(var * (1 - (v ** 2).sum(0)) - (a ** 2).sum(0),
                                JITTER * var))
        u = (mean[None] + self.old @ a + self.new[:, None] * sd[None]
             - self.best[:, None]) / SMOOTH
        return (np.log((np.logaddexp(0, u) + .1 / (1 + u * u)).mean(0))
                + math.log(SMOOTH))

    def value_and_slope(self, x):
        fit, var = self.fit, self.fit.spread ** 2
        kx, kb = fit.kernel(x[None], fit.X)[0], fit.kernel(x[None], self.baseline)[0]
        dkx = kx[:, None] * (fit.X - x) / fit.scales ** 2
        dkb = kb[:, None] * (self.baseline - x) / fit.scales ** 2
        mean = fit.middle + fit.spread * (fit.mean + kx @ fit.weights)
        solved = cho_solve((fit.L, True), kx)
        a = solve_triangular(self.Lb, var * (kb - self.solved.T @ kx), lower=True)
        da = solve_triangular(self.Lb, var * (dkb - self.solved.T @ dkx),
                              lower=True)
        left = var * (1 - kx @ solved) - a @ a
        if left > JITTER * var:
            sd = math.sqrt(left)
            dsd = (-var * (dkx.T @ solved) - da.T @ a) / sd
        else:
            sd, dsd = math.sqrt(JITTER * var), np.zeros_like(x)
        u = (mean + self.old @ a + self.new * sd - self.best) / SMOOTH
        c = 1 + u * u
        soft = np.logaddexp(0, u) + .1 / c
        w = (expit(u) - .2 * u / c ** 2) / SMOOTH / soft.sum()
        slope = (w.sum() * fit.spread * (dkx.T @ fit.weights)
                 + da.T @ (self.old.T @ w) + (w @ self.new) * dsd)
        return math.log(soft.mean()) + math.log(SMOOTH), slope


# ------------------------------------------------------------- the suggestions

# For `progress`: the shares of the time the fit takes, and within each
# formulation where drawing candidates starts and ends and the tries start.
FITTED, DRAW, DRAWN, TRIES = .06, .3, .68, .75


def _maximize(acq, frame, rng, progress):
    """The best point of `acq` in the frame, from RESTARTS of the best of
    RAW_SAMPLES points; near-equal ones are settled as _model.pick_restart
    settles them."""
    count = len(frame.free)
    limited = len(frame.A) + len(frame.E) > 0
    if limited:
        points = polytope(frame, RAW_SAMPLES, rng, lambda part: progress(
            DRAW + (DRAWN - DRAW) * part))
        rules = []
        if len(frame.A):
            rules.append(dict(type="ineq", fun=lambda z: frame.A @ z - frame.b,
                              jac=lambda z: frame.A))
        if len(frame.E):
            rules.append(dict(type="eq", fun=lambda z: frame.E @ z - frame.e,
                              jac=lambda z: frame.E))
        how = dict(method="SLSQP", constraints=rules)
    else:
        points = qmc.Sobol(count, scramble=True, seed=rng).random(RAW_SAMPLES)
        how = dict(method="L-BFGS-B")
    order = np.argsort(-acq.values(frame.full(points)), kind="stable")

    def loss(z):
        value, slope = acq.value_and_slope(frame.full(z[None])[0])
        return -value, -slope[frame.free]

    found = []
    for tried, start in enumerate(points[order[:RESTARTS]]):
        progress(TRIES + (1 - TRIES) * tried / RESTARTS)
        z = np.clip(minimize(loss, start, jac=True, bounds=[(0, 1)] * count,
                             options=dict(maxiter=2000), **how).x, 0, 1)
        if not np.all(np.isfinite(z)) or frame.broken(z) > 1e-7:
            z = start
        found.append((-loss(z)[0], z))
    top = max(value for value, _ in found)
    near = [z for value, z in found
            if value >= top - TIE_RTOL * max(1, abs(top))]
    pick = min(near, key=lambda z: tuple(np.round(z, TIE_DECIMALS)))
    return frame.full(pick[None])


def _refuse_expert_settings(robust, bo_config):
    if robust or bo_config:
        raise ValueError("The expert model settings (robust, bo_config) are "
                         "not available in the light version")


def suggest(X, Y, bounds, q, seed, *, robust=False, bo_config=None,
            constraints=(), equalities=(), fixed=None, progress=None):
    """q suggestions in the variables' own units, shape (q, dim)."""
    _refuse_expert_settings(robust, bo_config)
    progress = progress or (lambda part: None)
    low, span = bounds[0], bounds[1] - bounds[0]
    X = (np.asarray(X, dtype=float) - low) / span
    frame = Frame(X.shape[1], constraints, fixed or {}, equalities)
    rng = np.random.default_rng(seed)
    progress(0)
    fit = Fit(X, np.asarray(Y, dtype=float), seed)
    progress(FITTED)
    # Only points that may be the best so far matter to the score.
    mean, cov = fit.posterior(X)
    could_be = mean + _normals(2048, len(X), rng) @ _cholesky(cov).T
    baseline = X[np.unique(could_be.argmax(1))]
    draws = int(rng.integers(2 ** 31))
    for i in range(q):
        def part_done(part, i=i):
            progress(FITTED + (1 - FITTED) * (i + part) / q)
        acq = LogNEI(fit, baseline, _normals(512, len(baseline) + 1, draws))
        baseline = np.vstack([baseline, _maximize(acq, frame, rng, part_done)])
        part_done(1)
    return low + baseline[-q:] * span


def predict(X, Y, bounds, *, robust=False, bo_config=None):
    """(mean, sd) of the score at every row of X."""
    _refuse_expert_settings(robust, bo_config)
    X = (np.asarray(X, dtype=float) - bounds[0]) / (bounds[1] - bounds[0])
    mean, cov = Fit(X, np.asarray(Y, dtype=float)).posterior(X)
    return mean, np.sqrt(np.maximum(np.diag(cov), 0))
