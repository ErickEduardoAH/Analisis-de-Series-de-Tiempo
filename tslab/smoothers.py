"""Smoothing methods and point forecasts for univariate time series."""

from numbers import Integral

import numpy as np
import pandas as pd
from scipy.optimize import minimize, minimize_scalar

from .utils import extend_index


def ses_forecast(df, Xt, alpha, window=None, center=False, h=1, freq=None,
                 forecast_only=True):
    """Return simple exponential smoothing levels and flat forecasts.

    Parameters
    ----------
    df : pandas.DataFrame
        Training data in chronological order.
    Xt : str
        Numeric series to smooth.
    alpha : float
        Smoothing coefficient in (0, 1]. The first observation initializes
        the level. Each update gives weight alpha to the new observation.
    window : int or None, default None
        None uses the full recursive history. A positive integer restarts
        smoothing in each complete window and returns its final level.
        Incomplete windows have missing levels.
    center : bool, default False
        Align each window's level with its center instead of its right edge.
        Requires window. Centered values are retrospective, not predictions.
    h : int, default 1
        Number of periods to forecast. Use zero for smoothing only.
    freq : optional
        Frequency or numeric step for extend_index, e.g. "B" for weekdays.
    forecast_only : bool, default True
        Return only <Xt>_hat. False also includes the original columns.

    Returns
    -------
    pandas.DataFrame
        Historical levels and h copies of the final training level. Centering
        changes historical alignment only, never the forecast origin.
    """
    if isinstance(h, bool) or not isinstance(h, Integral) or h < 0:
        raise ValueError("h must be a non-negative integer.")
    if isinstance(alpha, bool) or not 0 < alpha <= 1:
        raise ValueError("alpha must be in (0, 1].")
    values = df[Xt]
    if values.empty or not pd.api.types.is_numeric_dtype(values):
        raise ValueError("Xt must contain numeric observations.")
    if not np.isfinite(values.to_numpy(dtype=float, na_value=np.nan)).all():
        raise ValueError("Xt must contain only finite observations.")

    if window is None:
        if center:
            raise ValueError("center=True requires a window size.")
        levels = values.ewm(alpha=alpha, adjust=False).mean()
        last_level = levels.iloc[-1]
    else:
        if (isinstance(window, bool) or not isinstance(window, Integral)
                or not 1 <= window <= len(values)):
            raise ValueError("window must be an integer between 1 and len(df).")
        # The initial observation carries the remaining weight in each window.
        weights = (1.0 - alpha) ** np.arange(window - 1, -1, -1)
        weights[1:] *= alpha
        levels = values.rolling(window).apply(weights.dot, raw=True)
        last_level = levels.iloc[-1]
        if center:
            levels = levels.shift(-((window - 1) // 2))

    result = df.reindex(extend_index(df.index, h, freq))
    name = f"{Xt}_hat"
    result[name] = np.concatenate((levels.to_numpy(), np.full(h, last_level)))
    return result[[name]] if forecast_only else result


def optimize_ses_alpha(df, Xt, window=None, center=False, freq=None,
                       bounds=(0.0001, 1)):
    """Minimize the mean squared error of lagged SES levels.

    df, Xt, window, center and freq follow ses_forecast. The horizon is
    fixed at zero. Use center=False for one-step forecast evaluation.
    Centered windows can include future observations and are descriptive only.
    bounds specifies the lower and upper limits of the alpha search.

    Return alpha_opt, mse_min and a history DataFrame sorted by alpha.
    """
    lower, upper = bounds
    if not 0 < lower < upper <= 1:
        raise ValueError("bounds must satisfy 0 < lower < upper <= 1.")
    if len(df) < 2 or (window is not None and window >= len(df)):
        raise ValueError("At least one observation must follow the initial window.")

    def ses_objective(alpha):
        """Evaluate and record the error for a single smoothing coefficient."""
        forecast = ses_forecast(
            df, Xt=Xt, alpha=alpha, window=window, center=center, h=0, freq=freq
        )
        errors = df[Xt] - forecast[f"{Xt}_hat"].shift(1)
        return (errors ** 2).mean()

    return _optimize_alpha(ses_objective, bounds)


def _optimize_alpha(objective, bounds):
    """Minimize a scalar loss and retain each evaluation for plotting."""
    history = []

    def evaluate(alpha):
        mse = objective(alpha)
        history.append((alpha, mse))
        return mse

    result = minimize_scalar(evaluate, bounds=bounds, method="bounded")
    if not result.success:
        raise RuntimeError(result.message)
    return {
        "alpha_opt": result.x,
        "mse_min": result.fun,
        "history": pd.DataFrame(history, columns=["alpha", "mse"]).sort_values("alpha"),
    }


def brown_forecast(df, Xt, alpha, window=None, center=False, h=1, freq=None,
                   forecast_only=True):
    """Estimate Brown's double exponential smoothing levels and forecasts.

    df contains the numeric column Xt in chronological order. Both passes
    use the same alpha in (0, 1) and start at the first observation.
    With window=None the entire history is used. Otherwise, restart both
    passes in each complete window and leave incomplete windows missing.
    center=True aligns historical estimates with the window centers only.

    The returned DataFrame stores historical levels and h future forecasts
    in <Xt>_hat. For step k the forecast is the final level plus k times
    the final trend. freq is passed to extend_index. Set forecast_only=False
    to keep the input columns or h=0 for historical smoothing only.
    """
    if isinstance(h, bool) or not isinstance(h, Integral) or h < 0:
        raise ValueError("h must be a non-negative integer.")
    if center and window is None:
        raise ValueError("center=True requires a window size.")
    levels, trends = _brown_components(df[Xt], alpha, window)
    forecasts = levels[-1] + np.arange(1, h + 1) * trends[-1]
    if window is not None:
        right = (window - 1) // 2 if center else 0
        levels = np.pad(levels, (window - 1 - right, right), constant_values=np.nan)

    result = df.reindex(extend_index(df.index, h, freq))
    name = f"{Xt}_hat"
    result[name] = np.concatenate((levels, forecasts))
    return result[[name]] if forecast_only else result


def _brown_components(series, alpha, window):
    """Return levels and trends at the right edges of complete windows."""
    if not 0 < alpha < 1:
        raise ValueError("alpha must be in (0, 1).")
    values = series.to_numpy(dtype=float, na_value=np.nan)
    if not values.size or not np.isfinite(values).all():
        raise ValueError("Xt must contain finite observations.")

    if window is None:
        first = pd.Series(values).ewm(alpha=alpha, adjust=False).mean()
        second = first.ewm(alpha=alpha, adjust=False).mean()
    else:
        if (isinstance(window, bool) or not isinstance(window, Integral)
                or not 1 <= window <= len(values)):
            raise ValueError("window must be an integer between 1 and len(df).")
        # Run the same two recursions across all complete windows in parallel.
        windows = np.lib.stride_tricks.sliding_window_view(values, window)
        first = second = windows[:, 0]
        for observation in windows[:, 1:].T:
            first = alpha * observation + (1 - alpha) * first
            second = alpha * first + (1 - alpha) * second

    levels = np.asarray(2 * first - second)
    trends = alpha / (1 - alpha) * np.asarray(first - second)
    return levels, trends


def optimize_brown_alpha(df, Xt, window=None, center=False, freq=None,
                         bounds=(1e-6, 1 - 1e-6)):
    """Minimize Brown's historical one-step mean squared forecast error.

    df contains the training column Xt. Use the full history (window=None)
    or restart smoothing in each trailing window. Centered windows are
    excluded to avoid look-ahead. freq is accepted for compatibility with
    optimize_ses_alpha; historical evaluation does not extend the index.
    bounds must lie strictly inside (0, 1).

    Return alpha_opt, mse_min and the evaluation history sorted by alpha.
    """
    lower, upper = bounds
    if not 0 < lower < upper < 1:
        raise ValueError("bounds must satisfy 0 < lower < upper < 1.")
    if center:
        raise ValueError("One-step forecast evaluation requires center=False.")
    if len(df) < 2 or (window is not None and window >= len(df)):
        raise ValueError("At least one observation must follow the initial window.")

    series = df[Xt]
    start = 1 if window is None else window
    actual = series.iloc[start:].to_numpy(dtype=float)

    def brown_objective(alpha):
        levels, trends = _brown_components(series, alpha, window)
        predictions = levels[:-1] + trends[:-1]
        return np.mean((actual - predictions) ** 2)

    return _optimize_alpha(brown_objective, bounds)


def _forecast(df, Xt, h, forecast_only, freq, *, use_mean):
    """Align one-step estimates and a constant forecast on the extended index."""
    if isinstance(h, bool) or not isinstance(h, Integral) or h < 0:
        raise ValueError("h must be a non-negative integer.")
    if not isinstance(df, pd.DataFrame) or df.empty:
        raise ValueError("df must be a non-empty DataFrame.")
    values = df[Xt]
    if not isinstance(values, pd.Series) or not pd.api.types.is_numeric_dtype(values):
        raise TypeError("Xt must identify one numeric column.")

    index = df.index
    # Preserve ISO date strings for joins with test data read directly from CSV.
    iso_dates = pd.api.types.is_string_dtype(index.dtype) and not isinstance(
        index, (pd.DatetimeIndex, pd.PeriodIndex)
    )
    if iso_dates:
        index = pd.to_datetime(index, format="%Y-%m-%d", errors="raise")
    extended = extend_index(index, int(h), freq=freq)
    future = extended[len(values):]
    if iso_dates:
        future = future.strftime("%Y-%m-%d").rename(df.index.name)

    # Shift only the historical estimates; future steps use the full training set.
    estimates = values.expanding().mean() if use_mean else values
    name = f"{Xt}_hat"
    forecasts = pd.DataFrame({name: estimates.iloc[-1]}, index=future)
    if forecast_only:
        return forecasts

    history = df[[Xt]].copy()
    history[name] = estimates.shift(1)
    return pd.concat([history, forecasts])


def mean_forecast(df, Xt, h=1, forecast_only=False, *, freq=None):
    """Forecast every future observation with the training sample mean.

    At time t the historical estimate uses only observations before t.
    The first estimate is missing. Missing values are skipped in the mean.

    Parameters
    ----------
    df : pandas.DataFrame
        Training observations in chronological order. The index may contain
        timestamps, periods, numeric positions or ISO dates (YYYY-MM-DD).
    Xt : str
        Name of the numeric series to forecast.
    h : int, default 1
        Number of future observations. Zero returns no future rows.
    forecast_only : bool, default False
        If True, return only the future rows and the forecast column.
    freq : optional
        Date frequency (e.g. "D") or numeric step passed to extend_index.
        By default, infer the frequency. Periods retain their own frequency.

    Returns
    -------
    pandas.DataFrame
        Columns Xt and <Xt>_hat over the training and forecast periods, or
        only <Xt>_hat for the forecast period if forecast_only is True.
        Future observations are missing. The input is not modified.
    """
    return _forecast(df, Xt, h, forecast_only, freq, use_mean=True)


def naive_forecast(df, Xt, h=1, forecast_only=False, *, freq=None):
    """Forecast every future observation with the last training observation.

    At time t the historical estimate equals the observation at t-1.
    The first estimate is missing. A missing last observation produces
    missing forecasts, without substituting an earlier value.

    Parameters
    ----------
    df : pandas.DataFrame
        Training observations in chronological order. The index may contain
        timestamps, periods, numeric positions or ISO dates (YYYY-MM-DD).
    Xt : str
        Name of the numeric series to forecast.
    h : int, default 1
        Number of future observations. Zero returns no future rows.
    forecast_only : bool, default False
        If True, return only the future rows and the forecast column.
    freq : optional
        Date frequency (e.g. "D") or numeric step passed to extend_index.
        By default, infer the frequency. Periods retain their own frequency.

    Returns
    -------
    pandas.DataFrame
        Columns Xt and <Xt>_hat over the training and forecast periods, or
        only <Xt>_hat for the forecast period if forecast_only is True.
        Future observations are missing. The input is not modified.
    """
    return _forecast(df, Xt, h, forecast_only, freq, use_mean=False)


def drift_forecast(df, Xt, h=1, freq=None, forecast_only=True):
    """Fit a line through the first and last observations and extrapolate it.

    Parameters
    ----------
    df : pandas.DataFrame
        Training data with at least two observations in chronological order.
    Xt : str
        Name of the numeric series to forecast.
    h : int, default 1
        Number of future periods to append.
    freq : optional
        Date frequency or numeric step passed to extend_index.
    forecast_only : bool, default True
        Return only the fitted and forecast column. Set False to also keep
        all original columns.

    Returns
    -------
    pandas.DataFrame
        Both modes include all training rows and the next h periods.
        The column <Xt>_hat contains fitted values followed by forecasts.
    """
    if isinstance(h, bool) or not isinstance(h, Integral) or h < 0:
        raise ValueError("h must be a non-negative integer.")
    n = len(df)
    if n < 2:
        raise ValueError("At least two observations are required.")

    first = df[Xt].iloc[0]
    drift = (df[Xt].iloc[-1] - first) / (n - 1)
    result = df.reindex(extend_index(df.index, h, freq))
    name = f"{Xt}_hat"
    result[name] = first + np.arange(n + h) * drift
    return result[[name]] if forecast_only else result


def wma_forecast(df, Xt, weights, center=False,
                 h=1, freq=None, forecast_only=True):

    """Smooth column Xt of df and recursively forecast h future periods.

    Weights are normalized and ordered from newest to oldest. Their count
    sets the window size. Centering affects historical alignment only.
    freq is passed to extend_index. Return the full <Xt>_hat column, plus
    the original columns when forecast_only is False.
    """
    if isinstance(h, bool) or not isinstance(h, Integral) or h < 0:
        raise ValueError("h must be a non-negative integer.")
    result = df.copy()

    weights = np.asarray(weights, dtype=float)

    if weights.ndim != 1 or len(weights) == 0:
        raise ValueError("Weights must be a non-empty vector.")

    if not np.isfinite(weights).all() or np.any(weights < 0):
        raise ValueError("Weights must be finite and non-negative.")

    if weights.sum() == 0:
        raise ValueError("The sum of weights must be positive.")

    window = len(weights)
    if window > len(result):
        raise ValueError("Invalid window size.")

    weights = weights / weights.sum()

    smoothed = result[Xt].rolling(
        window=window,
        center=center
    ).apply(
        weights[::-1].dot,
        raw=True
    )

    history = result[Xt].to_numpy(dtype=float).tolist()
    forecasts = []
    for _ in range(h):
        forecast = np.dot(
            history[-window:],
            weights[::-1]
        )
        forecasts.append(forecast)
        history.append(forecast)

    result = result.reindex(extend_index(result.index, h, freq))
    result[f"{Xt}_hat"] = np.concatenate((smoothed.to_numpy(), forecasts))

    if forecast_only:
        return result[[f"{Xt}_hat"]]

    return result


def optimize_wma_weights(df, Xt, window):
    """Fit nonnegative weights summing to one for column Xt of df.

    Minimize historical one-step MSE for a trailing window of fixed size.
    Return weights_opt (newest first), mse_min and solver success.
    """
    if (isinstance(window, bool) or not isinstance(window, Integral)
            or not 1 <= window < len(df)):
        raise ValueError("window must be an integer between 1 and len(df) - 1.")

    def objective(weights):
        """Score each observation against the preceding weighted average."""
        forecast = wma_forecast(
            df,
            Xt=Xt,
            weights=weights,
            center=False,
            h=0
        )
        errors = df[Xt] - forecast[f"{Xt}_hat"].shift(1)
        return (errors**2).mean()

    initial_weights = np.ones(window) / window
    constraints = {
        "type": "eq",
        "fun": lambda w: np.sum(w) - 1
    }
    result = minimize(
        objective,
        x0=initial_weights,
        method="SLSQP",
        bounds=[(0, 1)] * window,
        constraints=constraints
    )
    return {
        "weights_opt": result.x,
        "mse_min": result.fun,
        "success": result.success
    }
