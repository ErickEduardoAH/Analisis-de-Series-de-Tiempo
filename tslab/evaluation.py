"""Point forecast evaluation for univariate time series."""

from inspect import signature
from numbers import Integral

import numpy as np
import pandas as pd


def forecast_metrics(actual, forecast, train=None, m=1, dropna=True, suffix=None,
                     *, reference=None):
    """Compute nine error measures and optionally out-of-sample R squared.

    reference is a vector of benchmark forecasts aligned by position.
    R2_OS is one minus the ratio of squared error sums, or NaN for a
    perfect benchmark. With dropna, all scores use the same complete cases.

    actual and forecast are matching vectors. dropna removes incomplete
    pairs and incomplete training differences without changing lag m.
    train supplies the seasonal naive scale for MASE and RMSSE. Undefined
    scales and percentages return NaN. A pair of zeros contributes 0 to
    sMAPE. If supplied, suffix is appended to each key after an underscore.
    """
    actual = np.asarray(actual, dtype=float)
    forecast = np.asarray(forecast, dtype=float)
    if actual.ndim != 1 or actual.shape != forecast.shape:
        raise ValueError("Expected two vectors of equal length.")
    if reference is not None:
        reference = np.asarray(reference, dtype=float)
        if reference.shape != actual.shape:
            raise ValueError("reference must have the same shape as actual.")
    if dropna:
        valid = np.isfinite(actual) & np.isfinite(forecast)
        if reference is not None:
            valid &= np.isfinite(reference)
            reference = reference[valid]
        actual, forecast = actual[valid], forecast[valid]
    if not actual.size:
        raise ValueError("No observation pairs to evaluate.")

    scales = _training_scales(train, m, dropna)
    metrics = _scores(actual, forecast, reference, *scales)
    if suffix:
        return {f"{key}_{suffix}": value for key, value in metrics.items()}
    return metrics


def _training_scales(train, m, dropna=True):
    """Return the absolute and squared naive losses for one origin."""
    if train is None:
        return np.nan, np.nan
    train = np.asarray(train, dtype=float)
    if not isinstance(m, Integral) or m < 1:
        raise ValueError("m must be a positive integer.")
    if train.ndim != 1 or len(train) <= m:
        raise ValueError("Expected a training vector longer than m.")
    differences = train[m:] - train[:-m]
    if dropna:
        differences = differences[np.isfinite(differences)]
    if not differences.size or not np.any(differences != 0):
        return np.nan, np.nan
    return np.mean(np.abs(differences)), np.mean(differences**2)


def _scores(actual, forecast, reference, absolute_scale, squared_scale):
    """Pool errors, scaling each observation with its own training window."""
    errors = actual - forecast
    mae = np.mean(np.abs(errors))
    mse = np.mean(errors**2)
    mpe = mape = np.nan
    if not np.any(actual == 0):
        relative = errors / actual
        mpe = 100 * np.mean(relative)
        mape = 100 * np.mean(np.abs(relative))
    denominator = np.abs(actual) + np.abs(forecast)
    symmetric = np.divide(2 * np.abs(errors), denominator,
                          out=np.zeros_like(errors), where=denominator != 0)

    mase = np.mean(np.abs(errors) / absolute_scale)
    rmsse = np.sqrt(np.mean(errors**2 / squared_scale))
    metrics = {"ME": np.mean(errors), "MAE": mae, "MSE": mse,
               "RMSE": np.sqrt(mse), "MPE": mpe, "MAPE": mape,
               "sMAPE": 100 * np.mean(symmetric), "MASE": mase, "RMSSE": rmsse}
    if reference is not None:
        benchmark_loss = np.sum((actual - reference)**2)
        metrics["R2_OS"] = (1 - np.sum(errors**2) / benchmark_loss
                            if benchmark_loss > 0 else np.nan)
    return metrics


def _predict(function, train, test, Xt, m, freq, options):
    """Generate predictions from training data only and check their dates."""
    if "m" in signature(function).parameters:
        options = dict(options, m=m)
    forecast = function(train, Xt=Xt, h=len(test), freq=freq,
                        forecast_only=True, **options)
    if isinstance(forecast, tuple):
        forecast = forecast[0]
    predicted = forecast[f"{Xt}_hat"].tail(len(test))
    if not predicted.index.equals(test.index):
        raise ValueError(f"Forecast dates after {train.index[-1]} do not match "
                         "the test index. Check freq and missing periods.")
    return predicted.to_numpy(dtype=float)


def _horizon_scores(folds, has_reference):
    """Aggregate each lead time across origins, preserving overlapping tests."""
    actual, predicted, benchmark, absolute, squared = zip(*folds)
    # Missing leads in partial windows must not contribute to N or losses.
    actual = pd.DataFrame(actual).to_numpy(dtype=float)
    predicted = pd.DataFrame(predicted).to_numpy(dtype=float)
    if has_reference:
        benchmark = pd.DataFrame(benchmark).to_numpy(dtype=float)
    absolute, squared = np.asarray(absolute), np.asarray(squared)
    rows = []
    for j in range(actual.shape[1]):
        valid = np.isfinite(actual[:, j]) & np.isfinite(predicted[:, j])
        if has_reference:
            valid &= np.isfinite(benchmark[:, j])
        metrics = {}
        if valid.any():
            metrics = _scores(actual[valid, j], predicted[valid, j],
                              benchmark[valid, j] if has_reference else None,
                              absolute[valid], squared[valid])
        rows.append({"Horizon": j + 1, "N": int(valid.sum()), **metrics})
    return pd.DataFrame(rows).set_index("Horizon")


def time_series_cv(df, Xt, forecast_function, initial_window, h=1, step=1,
                   window_type="expanding", m=1, freq=None, *, reference=None,
                   by_horizon=False, allow_partial=False, return_forecasts=False,
                   **kwargs):
    """Evaluate a forecast function at successive origins in chronological order.

    df contains the target column Xt. initial_window specifies the first
    training size. "rolling" keeps that size fixed, while "expanding" keeps
    the first observation fixed. Move by step rows. By default only full
    windows of h rows are scored. With allow_partial=True each remaining
    origin forecasts up to h available observations. When step < h, tests
    overlap and several final windows may be shorter than h.

    m is the seasonal lag for scaled errors and the period for functions
    declaring an m parameter. freq controls index extension. Additional
    keyword arguments are held fixed across folds. The forecast function
    must return a DataFrame with <Xt>_hat, optionally followed by parameters
    in a tuple. Its final predictions must match the test dates.

    Return a DataFrame indexed by iteration with training and test bounds,
    sample sizes and forecast_metrics. Set reference to "naive",
    "seasonal_naive" (period m) or a forecast function to include R2_OS.
    A reference function receives no model kwargs; use functools.partial
    for its own parameters.

    With by_horizon=True return (iterations, horizons). Each horizon pools
    complete observations across origins, including N and the requested
    metrics. R2_OS uses pooled losses. MASE and RMSSE normalize errors
    using each origin's training data before aggregation. An undefined
    scale makes the corresponding aggregate undefined.

    return_forecasts=True appends a final DataFrame indexed by test date
    with iteration, horizon, actual, prediction, reference (NaN if omitted)
    and signed error. Overlapping windows retain one row per origin and date.
    """
    if window_type not in ("rolling", "expanding"):
        raise ValueError("window_type must be 'rolling' or 'expanding'.")
    for name, value in (("initial_window", initial_window), ("h", h),
                        ("step", step), ("m", m)):
        if isinstance(value, bool) or not isinstance(value, Integral) or value < 1:
            raise ValueError(f"{name} must be a positive integer.")
    stop = len(df) if allow_partial else len(df) - h + 1
    if initial_window <= m or initial_window >= stop:
        raise ValueError("Require initial_window > m and at least one valid test window.")
    if not df.index.is_unique or not df.index.is_monotonic_increasing:
        raise ValueError("The index must be unique and in chronological order.")

    if not callable(reference) and reference not in (None, "naive", "seasonal_naive"):
        raise ValueError("Expected a naive benchmark or a forecast function.")
    folds = []
    rows = []
    forecasts = []
    for end in range(initial_window, stop, step):
        start = end - initial_window if window_type == "rolling" else 0
        train = df.iloc[start:end].copy()
        test = df.iloc[end:end+h]
        predicted = _predict(forecast_function, train, test, Xt, m, freq, kwargs)
        actual = test[Xt].to_numpy(dtype=float)
        benchmark = None
        if callable(reference):
            benchmark = _predict(reference, train, test, Xt, m, freq, {})
        elif reference is not None:
            period = m if reference == "seasonal_naive" else 1
            benchmark = np.resize(train[Xt].tail(period).to_numpy(dtype=float), len(test))
        if by_horizon:
            folds.append((actual, predicted, benchmark, *_training_scales(train[Xt], m)))
        if return_forecasts:
            forecasts.append(pd.DataFrame({
                "Iteration": len(rows) + 1,
                "Horizon": np.arange(1, len(test) + 1),
                Xt: actual,
                f"{Xt}_hat": predicted,
                "Reference": np.nan if benchmark is None else benchmark,
                "Error": actual - predicted,
            }, index=test.index))
        rows.append({
            "Iteration": len(rows) + 1,
            "Train_start": train.index[0], "Train_end": train.index[-1],
            "Test_start": test.index[0], "Test_end": test.index[-1],
            "Train_size": len(train), "Test_size": len(test),
            **forecast_metrics(actual, predicted, train=train[Xt], m=m, reference=benchmark),
        })
    outputs = [pd.DataFrame(rows).set_index("Iteration")]
    if by_horizon:
        outputs.append(_horizon_scores(folds, reference is not None))
    if return_forecasts:
        outputs.append(pd.concat(forecasts))
    return tuple(outputs) if len(outputs) > 1 else outputs[0]


def statsmodels_cv(results, test, h=2, step=2, *, intervals=False, alpha=0.05):
    """Refit a univariate statsmodels model on expanding windows.

    Pass the original training fit and a chronological test Series. The
    fitted model must support apply(refit=True) and forecast, without exog.
    Only complete windows are returned. Overlapping dates retain one row
    per forecast origin. AutoReg coefficients use phi_0 and phi_<lag>.
    With intervals=True, get_prediction supplies pointwise prediction
    intervals of nominal coverage 1-alpha for each horizon. Adds forecast_std,
    lower, upper, inside (inclusive) and width to the returned table.
    """
    if intervals:
        if not 0 < alpha < 1:
            raise ValueError("alpha must be between 0 and 1.")
        if not callable(getattr(results, "get_prediction", None)):
            raise TypeError("Prediction intervals require get_prediction().")
    if not isinstance(test, pd.Series):
        raise TypeError("test must be a pandas Series.")
    if not callable(getattr(results, "apply", None)) or not callable(getattr(results, "forecast", None)):
        raise TypeError("Expected fitted results supporting apply and forecast.")
    model = results.model
    # k_exog no cuenta la constante que ARIMA guarda en exog.
    if model.exog is not None and getattr(model, "k_exog", 1):
        raise ValueError("Models with exogenous regressors are not supported.")
    train = pd.Series(np.ravel(model.endog), index=model.data.row_labels)
    if model.data.row_labels is None:
        train.index = pd.RangeIndex(-len(train), 0)
        if not pd.api.types.is_integer_dtype(test.index):
            raise ValueError("Fit with a pandas Series to retain the training dates.")
    data = pd.concat([train, test]).to_frame("actual")
    if not np.isfinite(data.to_numpy(dtype=float)).all():
        raise ValueError("Training and test values must be finite.")

    names = list(model.exog_names or [])
    if hasattr(model, "ar_lags"):
        if model.trend in ("c", "ct"):
            names[0] = "phi_0"
        if model.ar_lags:
            names[-len(model.ar_lags):] = [f"phi_{lag}" for lag in model.ar_lags]
    else:
        names = list(model.param_names)
    coefficients = []
    bounds = []

    def predict(history, *, Xt, h, freq, forecast_only):
        fitted = results.apply(history[Xt].to_numpy(), refit=True)
        coefficients.append(np.asarray(fitted.params))
        start = len(history)
        if intervals:
            prediction = fitted.get_prediction(start=start, end=start + h - 1)
            values = prediction.predicted_mean
            bounds.append(np.column_stack((prediction.se_mean, prediction.conf_int(alpha=alpha))))
        else:
            values = fitted.forecast(steps=h)
        return pd.DataFrame({f"{Xt}_hat": np.asarray(values)},
                            index=data.index[start:start + h])

    _, forecasts = time_series_cv(data, "actual", predict, len(train), h=h,
                                  step=step, return_forecasts=True)
    forecasts = forecasts.drop(columns="Reference").rename(columns={
        "Iteration": "window", "Horizon": "horizon", "actual_hat": "forecast",
        "Error": "error",
    })
    forecasts[names] = np.repeat(coefficients, h, axis=0)
    if intervals:
        forecasts[["forecast_std", "lower", "upper"]] = np.vstack(bounds)
        forecasts["inside"] = forecasts["actual"].between(forecasts["lower"], forecasts["upper"])
        forecasts["width"] = forecasts["upper"] - forecasts["lower"]
    return forecasts.rename_axis("date")
