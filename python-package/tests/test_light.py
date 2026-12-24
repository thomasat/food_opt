"""The light version against PyTorch: the same numbers, picks as good, and
every limit kept."""

import warnings

import numpy as np
import pytest
import torch
from botorch.acquisition import qLogNoisyExpectedImprovement
from botorch.fit import fit_gpytorch_mll
from botorch.sampling.normal import SobolQMCNormalSampler
from gpytorch.mlls import ExactMarginalLogLikelihood

from egbo import Optimizer, _engine, _engine_torch, _model, _model_light


@pytest.fixture
def light(monkeypatch):
    for name in ("NAME", "ERRORS", "INFEASIBLE", "suggest", "predict",
                 "sobol", "inside"):
        monkeypatch.setattr(_engine, name, getattr(_model_light, name))


def data(dim, n, seed, ties=False):
    r = np.random.default_rng(seed)
    X = r.random((n, dim))
    Y = 6 - 8 * ((X - .4) ** 2)[:, :3].sum(1) + r.normal(0, .3, n)
    if ties:                        # repeats, and scores on a coarse scale
        X[n // 2:] = X[:n - n // 2]
        Y = np.round(Y)
    return X, Y


def torch_fit(X, Y):
    torch.manual_seed(0)
    gp = _model.build_gp(torch.tensor(X), torch.tensor(Y)[:, None],
                         X.shape[1], False, None)
    mll = ExactMarginalLogLikelihood(gp.likelihood, gp)
    fit_gpytorch_mll(mll)
    return gp, mll


# ------------------------------------------------------------ the numbers


@pytest.mark.parametrize("dim, n, ties", [
    (2, 6, False), (4, 12, False), (4, 12, True), (8, 30, False),
    (12, 40, False)])
def test_the_same_numbers_as_pytorch(dim, n, ties):
    X, Y = data(dim, n, dim, ties)
    gp, mll = torch_fit(X, Y)
    theta = np.r_[gp.likelihood.noise.item(), gp.mean_module.constant.item(),
                  gp.covar_module.lengthscale.detach().numpy().ravel()]
    standard = (Y - Y.mean()) / Y.std(ddof=1)
    mll.train()
    fitted = -mll(gp(*gp.train_inputs), gp.train_targets).item()
    mll.eval()
    assert _model_light.misfit(theta, X, standard)[0] == pytest.approx(
        fitted, rel=1e-6)
    # Its own fit is at least as good as PyTorch's.
    own = _model_light.Fit(X, Y)
    assert _model_light.misfit(own.theta, X, standard)[0] <= fitted + 1e-4

    fit = _model_light.Fit(X, Y, theta=theta)
    where = np.random.default_rng(1).random((40, dim))
    post = gp.posterior(torch.tensor(where))
    mean, cov = fit.posterior(where)
    np.testing.assert_allclose(mean, post.mean.detach().numpy().ravel(), 1e-6)
    np.testing.assert_allclose(np.sqrt(np.diag(cov)),
                               post.variance.detach().sqrt().numpy().ravel(),
                               1e-6)

    acq = _model.build_acqf(gp, torch.tensor(X), torch.tensor(Y)[:, None], None)
    points = torch.tensor(where)[:, None].requires_grad_()
    value = acq(points)
    value.sum().backward()
    draws = acq.sampler.base_samples.detach().numpy().reshape(512, -1)
    ours = _model_light.LogNEI(fit, acq.X_baseline.numpy(), draws)
    np.testing.assert_allclose(ours.values(where), value.detach().numpy(), 1e-6)
    slope = np.array([ours.value_and_slope(x)[1] for x in where])
    theirs = points.grad.numpy()[:, 0]
    off = np.linalg.norm(slope - theirs, axis=1)
    assert (off <= 1e-5 * np.linalg.norm(theirs, axis=1) + 1e-12).all()


def test_predictions_match(light):
    X, Y = data(4, 14, 3)
    bounds = np.array([np.zeros(4), np.ones(4)])
    mean, sd = _model_light.predict(X, Y, bounds)
    other_mean, other_sd = _engine_torch.predict(X, Y, bounds)
    np.testing.assert_allclose(mean, other_mean, atol=.02)
    np.testing.assert_allclose(sd, other_sd, atol=.02)


# -------------------------------------------------------------- the picks


def pick_gaps(seeds):
    """PyTorch's own log score of the light pick less that of its own, on
    the same data, over 8192 fresh draws."""
    out = []
    for seed in seeds:
        dim = (3, 4, 6, 8)[seed % 4]
        X, Y = data(dim, 8 + 2 * (seed % 7), 100 + seed)
        bounds = np.array([np.zeros(dim), np.ones(dim)])
        rows = [(np.arange(3), -np.ones(3), -1.2)] if seed % 2 else []
        picks = np.vstack([
            engine.suggest(X, Y, bounds, 1, seed, constraints=rows)
            for engine in (_model_light, _engine_torch)])
        gp, _ = torch_fit(X, Y)
        judge = qLogNoisyExpectedImprovement(
            gp, torch.tensor(X),
            sampler=SobolQMCNormalSampler(torch.Size([8192]), seed=7))
        with torch.no_grad():
            ours, theirs = judge(torch.tensor(picks)[:, None]).tolist()
        out.append(ours - theirs)
    return np.array(out)


@pytest.mark.parametrize("part", range(4))
def test_picks_are_as_good(part):
    gaps = pick_gaps(range(part, 40, 4))
    assert (gaps >= -.05).sum() >= 9, gaps          # of 10
    assert abs(np.median(gaps)) <= .005, gaps


# ------------------------------------------------------------- the limits


def random_project(seed):
    r = np.random.default_rng(seed)
    opt = Optimizer(seed=seed)
    dim = int(r.integers(4, 9))
    names = [f"i{k}" for k in range(dim)]
    for name in names:
        opt.add_ingredient(name, 0, float(r.uniform(40, 70)))
    opt.add_objective("Taste", 1)
    kind = seed % 6
    if kind != 5:
        opt.set_formulation_total(100)
    if kind == 1:                                   # a limit a hair wide
        opt.add_quantity_constraint(names[:2], min_val=30, max_val=30.01)
    if kind == 2:
        fat = r.uniform(0, 60, dim)
        opt.set_property_values("Fat", dict(zip(names, map(float, fat))))
        # Equal parts always meet it, so the project is a possible one.
        opt.add_constraint("Fat", min_val=float(fat.mean()) - 4,
                           max_val=float(fat.mean()) + 4)
    if kind == 3:
        opt.fix(names[0], 12)
    if kind == 4:
        opt.set_calculation(names[0], f"10% of {names[1]}")
        opt.set_calculation(names[-1], "Fill to total")
        opt.set_range(names[-1], 15, 40)
    if kind == 5:
        opt.add_quantity_constraint(names[:2], max_val=50)
    return opt, names


@pytest.mark.parametrize("part", range(3))
def test_full_batches_inside_every_limit(light, part):
    for seed in range(part, 60, 3):
        opt, names = random_project(seed)
        r = np.random.default_rng(seed)
        for turn, n in enumerate((5, 4)):
            if turn and seed % 6 == 0:              # added late, kept above 0
                opt.add_ingredient("late", 2, 9, keep_lowest=True)
            rows = opt.ask(n)
            assert len(rows) == n
            for row in rows:
                assert opt._feasible(row), (seed, row)
                for v in opt.variables:
                    if not v.calculation:
                        assert v.low - 1e-6 <= row[v.name] <= v.high + 1e-6
                assert row not in [h["recipe"] for h in opt.history()]
                opt.tell({k: max(0.0, v) for k, v in row.items()},
                         {"Taste": float(r.uniform(2, 9))})


def test_a_fill_held_at_one_amount(light):
    opt = Optimizer(seed=1)
    for name in "ABC":
        opt.add_ingredient(name, 0, 60)
    opt.add_ingredient("Water", 40, 40)
    opt.add_objective("Taste", 1)
    opt.set_calculation("Water", "Fill to total")
    opt.set_formulation_total(100)
    for n in (5, 3):
        for row in opt.ask(n):
            assert row["Water"] == pytest.approx(40, abs=1e-4)
            opt.tell(row, {"Taste": row["A"] / 6})


def test_limits_nothing_meets_are_refused(light):
    opt, names = random_project(5)
    opt.add_quantity_constraint(names[:1], min_val=30)
    opt.add_quantity_constraint(names[1:2], min_val=30)
    with pytest.raises(ValueError, match="No formulation"):
        opt.ask(2)


# ------------------------------------------------------------ the options


def test_the_same_project_suggests_the_same_twice(light):
    def batch():
        opt, _ = random_project(4)
        for row in opt.ask(5):
            opt.tell(row, {"Taste": row["i1"] / 10})
        return opt.ask(3)
    assert batch() == batch()


@pytest.mark.parametrize("options", [
    {"robust": True}, {"bo_config": {"kernel": "rbf"}}])
def test_expert_settings_are_refused(light, options):
    opt = Optimizer(seed=1, **options)
    opt.add_ingredient("A", 0, 10)
    opt.add_objective("Taste", 1)
    for _ in range(5):
        opt.tell({"A": 1}, {"Taste": 5})
    with pytest.raises(ValueError, match="not available in the light version"):
        opt.ask(1)


def test_progress_counts_finished_work(light):
    def batch(progress):
        opt, _ = random_project(2)
        for row in opt.ask(5):
            opt.tell(row, {"Taste": row["i1"] / 10})
        return opt.ask(3, progress=progress)
    seen = []
    assert batch(seen.append) == batch(None)
    assert seen == sorted(seen) and seen[0] == 0 and seen[-1] == 1
    assert len(set(seen)) > 20


def test_quiet(light):
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        opt, _ = random_project(0)
        for row in opt.ask(5):
            opt.tell(row, {"Taste": 5})         # every score the same
        opt.ask(2)
