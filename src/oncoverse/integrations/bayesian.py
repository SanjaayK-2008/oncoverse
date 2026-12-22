from __future__ import annotations

from collections.abc import Mapping
from numbers import Integral
from typing import Any

import numpy as np

from .conversion import feature_matrix
from .lazy import require


def _positive_integer(value: int, name: str) -> int:
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, Integral) or value < 1:
        raise ValueError(f"{name} must be a positive integer")
    return int(value)


def _seed(value: int) -> int:
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, Integral) or value < 0:
        raise ValueError("seed must be a non-negative integer")
    return int(value)


def _linear_data(data: Any) -> tuple[np.ndarray, np.ndarray]:
    if isinstance(data, Mapping):
        if "X" not in data or "y" not in data:
            raise ValueError("data mapping must contain 'X' and 'y'")
        X, y = data["X"], data["y"]
    elif isinstance(data, (tuple, list)) and len(data) == 2:
        X, y = data
    else:
        raise TypeError("data must be an (X, y) pair or a mapping containing 'X' and 'y'")
    features = feature_matrix(X, name="X", ndim=(1, 2))
    if features.ndim == 1:
        features = features[:, None]
    targets = feature_matrix(y, name="y", ndim=(1, 2))
    if targets.ndim == 2:
        if targets.shape[1] != 1:
            raise ValueError("y must be a single response variable")
        targets = targets[:, 0]
    if features.shape[0] < 2 or features.shape[0] != targets.shape[0]:
        raise ValueError("X and y must contain at least two aligned observations")
    return features, targets


def sample_pymc_linear(
    data: Any,
    draws: int = 500,
    tune: int = 500,
    chains: int = 2,
    seed: int = 0,
    **kwargs: Any,
) -> Any:
    """Sample a Bayesian linear regression with PyMC and return InferenceData."""
    features, targets = _linear_data(data)
    draw_count = _positive_integer(draws, "draws")
    tuning_steps = _positive_integer(tune, "tune")
    chain_count = _positive_integer(chains, "chains")
    random_seed = _seed(seed)
    pymc = require("pymc")
    options = dict(kwargs)
    options.setdefault("random_seed", random_seed)
    options.setdefault("cores", 1)
    options.setdefault("progressbar", False)
    with pymc.Model() as model:
        intercept = pymc.Normal("intercept", mu=0.0, sigma=10.0)
        beta = pymc.Normal("beta", mu=0.0, sigma=10.0, shape=features.shape[1])
        sigma = pymc.HalfNormal("sigma", sigma=1.0)
        pymc.Normal("y", mu=intercept + features @ beta, sigma=sigma, observed=targets)
        return pymc.sample(draws=draw_count, tune=tuning_steps, chains=chain_count, **options)


def pymc_diagnostics(idata: Any) -> dict[str, Any]:
    """Return ArviZ posterior summary, R-hat, and effective sample sizes."""
    if idata is None:
        raise ValueError("idata must not be None")
    arviz = require("arviz")
    return {"summary": arviz.summary(idata), "rhat": arviz.rhat(idata), "ess": arviz.ess(idata)}


def sample_numpyro_linear(
    data: Any,
    draws: int = 500,
    tune: int = 500,
    chains: int = 2,
    seed: int = 0,
    **kwargs: Any,
) -> dict[str, np.ndarray]:
    """Sample a Bayesian linear regression with NumPyro NUTS."""
    features, targets = _linear_data(data)
    draw_count = _positive_integer(draws, "draws")
    tuning_steps = _positive_integer(tune, "tune")
    chain_count = _positive_integer(chains, "chains")
    random_seed = _seed(seed)
    numpyro = require("numpyro")

    def model() -> None:
        beta = numpyro.sample(
            "beta", numpyro.dist.Normal(0.0, 10.0).expand([features.shape[1]]).to_event(1)
        )
        intercept = numpyro.sample("intercept", numpyro.dist.Normal(0.0, 10.0))
        sigma = numpyro.sample("sigma", numpyro.dist.HalfNormal(1.0))
        numpyro.sample("y", numpyro.dist.Normal(intercept + features @ beta, sigma), obs=targets)

    options = dict(kwargs)
    options.setdefault("progress_bar", False)
    options.setdefault("chain_method", "sequential")
    mcmc = numpyro.infer.MCMC(
        numpyro.infer.NUTS(model),
        num_warmup=tuning_steps,
        num_samples=draw_count,
        num_chains=chain_count,
        **options,
    )
    mcmc.run(numpyro.random.PRNGKey(random_seed))
    return {name: np.asarray(values) for name, values in mcmc.get_samples(group_by_chain=False).items()}


__all__ = ["pymc_diagnostics", "sample_numpyro_linear", "sample_pymc_linear"]
