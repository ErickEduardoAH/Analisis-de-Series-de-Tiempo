"""Mean and naïve point forecasts for univariate time series."""

from numbers import Integral
import pandas as pd
from .utils import extend_index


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
