"""_engine.py over PyTorch: NumPy in, NumPy out, around _model.py and the
samplers of _start.py."""
from __future__ import annotations

import numpy as np
import torch
from botorch.exceptions.errors import BotorchError, InfeasibilityError
from botorch.fit import fit_gpytorch_mll
from botorch.utils.transforms import normalize
from gpytorch.mlls import ExactMarginalLogLikelihood

from egbo import _model
from egbo._start import polytope_points, sobol_pool

NAME = "torch"
ERRORS = (BotorchError, torch.linalg.LinAlgError)
INFEASIBLE = InfeasibilityError


def _double(values):
    return torch.tensor(np.asarray(values, dtype=float), dtype=torch.double)


def _rows(constraints):
    return [(torch.tensor(np.asarray(columns), dtype=torch.long),
             _double(coeffs), bound) for columns, coeffs, bound in constraints]


def suggest(X, Y, bounds, q, seed, *, robust=False, bo_config=None,
            constraints=(), equalities=(), fixed=None, progress=None):
    out = _model.suggest(
        _double(X), _double(Y).unsqueeze(-1), _double(bounds), q, seed,
        robust=robust, bo_config=bo_config,
        inequality_constraints=_rows(constraints), fixed_features=fixed,
        equality_constraints=_rows(equalities) or None, progress=progress)
    return out.numpy()


def predict(X, Y, bounds, *, robust=False, bo_config=None):
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(0)
        train_X = normalize(_double(X), _double(bounds))
        gp = _model.build_gp(train_X, _double(Y).unsqueeze(-1),
                             train_X.shape[1], robust, bo_config)
        fit_gpytorch_mll(ExactMarginalLogLikelihood(gp.likelihood, gp))
        with torch.no_grad():
            post = gp.posterior(train_X)
        return (post.mean.squeeze(-1).numpy(),
                post.variance.clamp_min(0).sqrt().squeeze(-1).numpy())


def sobol(size, dim, seed, skip, fixed):
    return sobol_pool(size, dim, seed, skip, fixed).numpy()


def inside(n, dim, constraints, fixed, seed, equalities=()):
    return polytope_points(n, dim, _rows(constraints), fixed, seed,
                           _rows(equalities)).numpy()
