"""Time series decomposition by seasonal regression."""

import numpy as np
import pandas as pd
import statsmodels.api as sm

from .utils import extend_index


def regression_decomposition(
        df,
        Xt,
        m,
        degree=1,
        model="additive",
        h=1,
        freq=None,
        return_params=False,
        forecast_only=False,
        *,
        polynomial_regressors=None
    ):
    """Fit a polynomial time trend and seasonal indicators to df[Xt].

    m is the cycle length. degree includes powers 1 through degree unless
    polynomial_regressors specifies distinct positive powers (empty for a
    constant trend). Time is standardized using the training sample only.
    model="multiplicative" fits log values without retransformation correction.

    Extend by h periods at frequency freq. Return trend, seasonal, residual
    and fitted/forecast columns, or just <Xt>_hat if forecast_only.
    return_params also returns OLS statistics before seasonal normalization.
    """
    if not isinstance(h, (int, np.integer)) or h < 0:
        raise ValueError("h must be a nonnegative integer.")

    result = df.copy()
    x = result[Xt].to_numpy(dtype=float)
    n = len(x)

    if model not in ("additive", "multiplicative"):
        raise ValueError("Invalid decomposition model.")

    if not isinstance(m, (int, np.integer)) or m < 2:
        raise ValueError("Invalid seasonal period.")

    if polynomial_regressors is None:
        if not isinstance(degree, (int, np.integer)) or not 1 <= degree < n:
            raise ValueError("Invalid polynomial degree.")
        powers = range(1, degree + 1)
    else:
        powers = tuple(polynomial_regressors)
        if (any(not isinstance(k, (int, np.integer)) or k < 1 for k in powers)
                or len(set(powers)) != len(powers)):
            raise ValueError("Expected distinct positive integer powers.")
    n_trend = len(powers) + 1

    if n < 2 * m:
        raise ValueError("At least two seasonal cycles are required.")

    if not np.isfinite(x).all():
        raise ValueError("The series contains missing or infinite values.")

    if model == "multiplicative" and np.any(x <= 0):
        raise ValueError("The series must be strictly positive.")

    y = np.log(x) if model == "multiplicative" else x
    t = np.arange(1, n + h + 1, dtype=float)
    t_scaled = (t - t[:n].mean()) / t[:n].std()
    trend_matrix = np.column_stack(
        [t_scaled**k for k in (0, *powers)]
    )
    season = np.arange(n + h) % m
    seasonal_matrix = np.eye(m)[season, 1:]

    X = np.column_stack(
        (trend_matrix, seasonal_matrix)
    )

    if n <= X.shape[1]:
        raise ValueError("Insufficient observations.")

    fit = sm.OLS(y, X[:n]).fit()
    trend = trend_matrix @ fit.params[:n_trend]
    seasonal = seasonal_matrix @ fit.params[n_trend:]
    seasonal_mean = seasonal[:m].mean()
    trend = trend + seasonal_mean
    seasonal = seasonal - seasonal_mean

    if model == "additive":
        fitted = trend + seasonal
        residuals = x - fitted[:n]

    else:
        trend = np.exp(trend)
        seasonal = np.exp(seasonal)
        fitted = trend * seasonal
        residuals = x / fitted[:n]

    result = result.reindex(extend_index(result.index, h, freq))

    result[f"{Xt}_trend"] = trend
    result[f"{Xt}_seasonal"] = seasonal
    result[f"{Xt}_resid"] = np.concatenate((residuals, np.full(h, np.nan)))
    result[f"{Xt}_hat"] = fitted

    if forecast_only:
        result = result[[f"{Xt}_hat"]]

    if return_params:
        names = (
            ["Intercept"]
            + [f"Trend_{k}" for k in powers]
            + [f"Season_{j}" for j in range(2, m + 1)]
        )
        params_df = pd.DataFrame({
            "Coeficiente": fit.params,
            "Error estándar": fit.bse,
            "Estadístico t": fit.tvalues,
            "Valor p": fit.pvalues
        }, index=names)

        return result, params_df
    return result
