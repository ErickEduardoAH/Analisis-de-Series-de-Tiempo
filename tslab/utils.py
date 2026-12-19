import pandas as pd
import numpy as np

def extend_index(index, h, freq=None):

    if h == 0:
        return index

    # DatetimeIndex
    if isinstance(index, pd.DatetimeIndex):
        freq = freq or index.freq

        if freq is None and len(index) >= 3:
            freq = pd.infer_freq(index)

        if freq is None:
            raise ValueError("Unable to infer the temporal frequency.")

        future_index = pd.date_range(
            start=index[-1],
            periods=h+1,
            freq=freq,
            name=index.name
        )[1:]

    # PeriodIndex
    elif isinstance(index, pd.PeriodIndex):
        future_index = pd.period_range(
            start=index[-1]+1,
            periods=h,
            freq=index.freq,
            name=index.name
        )

    # Numeric index
    elif pd.api.types.is_numeric_dtype(index.dtype):
        step = freq if freq is not None else (
            index[-1]-index[-2] if len(index) > 1 else 1
        )

        future_index = pd.Index(
            index[-1] + step*np.arange(1, h+1),
            name=index.name
        )

    else:
        raise TypeError("Unsupported index type.")

    return index.append(future_index)
