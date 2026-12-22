from __future__ import annotations

from typing import Any

import numpy as np

from .conversion import feature_matrix
from .lazy import import_api


def _regression_inputs(y: Any, X: Any, add_constant: bool) -> tuple[np.ndarray, np.ndarray]:
    targets = feature_matrix(y, name="y", ndim=1)
    values = feature_matrix(X, name="X", ndim=2)
    if targets.shape[0] != values.shape[0]:
        raise ValueError("y rows must align with X rows")
    if add_constant:
        intercept = np.ones((values.shape[0], 1), dtype=float)
        values = np.concatenate((intercept, values), axis=1)
    return targets, values


def _plain_summary(result: Any) -> dict[str, Any]:
    summary: dict[str, Any] = {
        "nobs": int(result.nobs),
        "df_model": float(result.df_model),
        "df_resid": float(result.df_resid),
        "params": np.asarray(result.params).tolist(),
        "bse": np.asarray(result.bse).tolist(),
        "tvalues": np.asarray(result.tvalues).tolist(),
        "pvalues": np.asarray(result.pvalues).tolist(),
        "conf_int": np.asarray(result.conf_int()).tolist(),
        "converged": bool(getattr(result, "converged", False)),
    }
    for name in ("rsquared", "rsquared_adj", "aic", "bic", "llf", "prsquared", "llr", "llr_pvalue"):
        if hasattr(result, name):
            summary[name] = float(getattr(result, name))
    return summary


def _return_result(result: Any, summary: bool) -> Any:
    return (result, _plain_summary(result)) if summary else result


def fit_ols(
    y: Any,
    X: Any,
    *,
    summary: bool = False,
    add_constant: bool = False,
    **fit_kwargs: Any,
) -> Any:
    """Fit statsmodels OLS and optionally return the result with a plain-dict summary."""
    if not isinstance(summary, (bool, np.bool_)) or not isinstance(add_constant, (bool, np.bool_)):
        raise ValueError("summary and add_constant must be boolean")
    model_class = import_api("statsmodels", "api.OLS")
    targets, values = _regression_inputs(y, X, add_constant)
    return _return_result(model_class(targets, values).fit(**fit_kwargs), summary)


def fit_logit(
    y: Any,
    X: Any,
    *,
    summary: bool = False,
    add_constant: bool = False,
    **fit_kwargs: Any,
) -> Any:
    """Fit statsmodels Logit for binary 0/1 targets and optionally summarize it."""
    if not isinstance(summary, (bool, np.bool_)) or not isinstance(add_constant, (bool, np.bool_)):
        raise ValueError("summary and add_constant must be boolean")
    model_class = import_api("statsmodels", "api.Logit")
    targets, values = _regression_inputs(y, X, add_constant)
    if not np.isin(targets, [0, 1]).all() or np.unique(targets).size != 2:
        raise ValueError("y must contain both binary classes encoded as 0/1 or boolean")
    fit_kwargs.setdefault("disp", False)
    return _return_result(model_class(targets, values).fit(**fit_kwargs), summary)


fit_logistic_regression = fit_logit


def compare_groups(a: Any, b: Any, method: str = "ttest_ind", **kwargs: Any) -> Any:
    """Delegate a two-group SciPy test to the scientific adapters."""
    from .scientific import mannwhitneyu, ttest_ind

    if not isinstance(method, str):
        raise TypeError("method must be a string")
    name = method.lower().replace("-", "_")
    if name in {"ttest", "ttest_ind"}:
        return ttest_ind(a, b, **kwargs)
    if name in {"welch", "welchs"}:
        kwargs.setdefault("equal_var", False)
        return ttest_ind(a, b, **kwargs)
    if name in {"mannwhitney", "mannwhitneyu"}:
        return mannwhitneyu(a, b, **kwargs)
    raise ValueError("method must be 'ttest_ind', 'welch', or 'mannwhitneyu'")


__all__ = ["compare_groups", "fit_logistic_regression", "fit_logit", "fit_ols"]
