"""egbo: batch Bayesian optimization of formulation recipes."""

import warnings

with warnings.catch_warnings():
    # GPyTorch's libraries call torch.jit.script at import; PyTorch's
    # deprecation notice about it is not ours to act on.
    warnings.filterwarnings("ignore", message=r".*torch\.jit\.script.*",
                            category=FutureWarning)
    from egbo.optimizer import Optimizer

__version__ = "0.1.0"

__all__ = ["Optimizer", "__version__"]
