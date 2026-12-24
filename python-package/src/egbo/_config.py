"""The expert model settings (`bo_config`): a port of food_bo.py
validate_bo_config."""
from __future__ import annotations

_KERNELS = {"matern52", "matern32", "rbf", "linear", "poly2"}
_LENGTHSCALE = {"default", "long", "short"}
_NOISE = {"default", "low", "fixed_tiny"}
_ACQ = {"qlognei", "qlogei", "qucb"}


def check_bo_config(spec):
    """Refuse an unknown key or value (validate_bo_config would silently
    replace it with the default)."""
    if not spec:
        return
    if not isinstance(spec, dict):
        raise ValueError(f"bo_config must be a dict, not {spec!r}")
    allowed = {"kernel": _KERNELS, "lengthscale_prior": _LENGTHSCALE,
               "noise": _NOISE, "acquisition": _ACQ}
    for key, value in spec.items():
        if key not in allowed:
            raise ValueError(f"bo_config: unknown setting '{key}'; use "
                             f"{', '.join(sorted(allowed))}")
        if str(value).strip().lower() not in allowed[key]:
            raise ValueError(f"bo_config: {key} {value!r} is not one of "
                             f"{', '.join(sorted(allowed[key]))}")


def validate_bo_config(spec):
    """Coerce a raw config dict to valid values. Returns None for an empty/None
    spec (None => library defaults, identical to the standard arm)."""
    if not spec:
        return None

    def pick(key, allowed, default):
        v = str(spec.get(key, default)).strip().lower()
        return v if v in allowed else default

    return {
        "kernel": pick("kernel", _KERNELS, "matern52"),
        "lengthscale_prior": pick("lengthscale_prior", _LENGTHSCALE, "default"),
        "noise": pick("noise", _NOISE, "default"),
        "acquisition": pick("acquisition", _ACQ, "qlognei"),
    }
