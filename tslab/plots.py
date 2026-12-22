"""Time series plots, reference lines and bands."""

from decimal import Decimal, ROUND_DOWN

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# Paleta de visualización
MAINBLUE = "#1F4E79"
DARKBLUE = "#00008B"
SOFTBLUE = "#EAEAF2"
TEAL = "#008080"
ORANGE = "#E67E00"
RED = "#FF0000"

# Paleta editorial
LIGHTBLUE = "#E1F0FF"
BOOKGRAY = "#F3F4F5"
BOOKDARKGRAY = "#4A4A4A"
CODEGREEN = "#3A7D44"
CODEBLUE = "#235789"
CODEORANGE = "#C56A1A"
SUCCESSGREEN = "#2E8B57"
IDEA = "#1F7179"
WARNINGORANGE = "#D97706"
EXAMPLEGRAY = "#F7F8FA"
DARKGRAY = "#555555"

# Fondos complementarios para cajas
SOFTGREEN = "#F1F8F4"
SOFTTEAL = "#EDF5F5"
SOFTORANGE = "#FFF7ED"
WHITE = "#FFFFFF"

def configure():
    """Apply the book style to subsequent Matplotlib figures.

    Importing the module leaves global settings unchanged. Explicit options
    in ts_series take precedence over these defaults.
    """
    mpl.rcParams.update({
        "figure.figsize": (12, 4),
        "figure.facecolor": "white",
        "axes.facecolor": SOFTBLUE,
        "axes.edgecolor": "#999999",
        "axes.linewidth": 0.6,
        "axes.grid": True,
        "axes.axisbelow": True,
        "axes.titlecolor": MAINBLUE,
        "axes.prop_cycle": mpl.cycler(color=[DARKBLUE, TEAL, ORANGE, MAINBLUE]),
        "grid.color": "#B0B0B0",
        "grid.alpha": 0.4,
        "grid.linewidth": 0.6,
        "lines.linewidth": 1.5,
        "legend.frameon": False,
        "text.usetex": False,
        "mathtext.fontset": "dejavusans",
    })


def _bands(bands):
    """Normalize a pair, a sequence of pairs or a band mapping."""
    if bands is None:
        return ()
    if isinstance(bands, dict):
        return bands.items()
    if len(bands) == 2 and all(pd.api.types.is_scalar(v) for v in bands):
        bands = [bands]
    return ((limits, {}) for limits in bands)


def _x_position(value, time):
    """Parse date strings using the time axis timezone."""
    if isinstance(time, pd.DatetimeIndex) and isinstance(value, str):
        return pd.Timestamp(value, tz=time.tz)
    return value


def ts_series(
    df,
    column,
    *,
    additional=None,
    color=MAINBLUE,
    levels=None,
    verticals=None,
    yband=None,
    xband=None,
    band_color="blue",
    band_alpha=0.3,
    title=None,
    xlabel="Tiempo",
    ylabel=None,
    figsize=(15, 5),
    linewidth=1.3,
    alpha=1.0,
    use_index=True,
    xticks=None,
    yticks=None,
    xlim=None,
    ylim=None,
    legend=False,
    ax=None,
    **line_kwargs,
):
    """Plot a time series with optional reference lines and bands.

    Parameters
    ----------
    df : pandas.DataFrame
        Data with one observation per row.
    column : str
        Main series column name.
    additional : dict, optional
        Map column names to colors or ax.plot options such as linewidth,
        alpha, marker, linestyle and label. Lines are solid by default.
    color : str
        Main series color, default MAINBLUE.
    levels : dict, optional
        Map numeric heights to ax.axhline options. Use show_value=True
        to append the value truncated to two decimal places to the label.
        Without a label, only the value is shown unless show_value=False.
        The default is a solid MAINBLUE line.
    verticals : dict, optional
        Map index values or positions (starting at 1) when use_index=False
        to ax.axvline options. Date strings and pandas timestamps are supported.
    yband, xband : pair, sequence of pairs or dict, optional
        Horizontal and vertical spans, e.g. yband=(26, 28) or xband=[(1, 3),
        (6, 8)]. A mapping from pairs to ax.axhspan or ax.axvspan options
        customizes each span. Explicit facecolor overrides color.
    band_color, band_alpha : color and float
        Default fill color and opacity (blue and 0.3).
    title, xlabel, ylabel : str, optional
        Plot and axis titles supporting MathText. The default y label is column.
    figsize : tuple
        New figure dimensions in inches, default (15, 5).
    linewidth, alpha : float
        Default line width in points and opacity from 0 to 1.
    use_index : bool, default True
        Use the DataFrame index for the horizontal axis. Set False for
        positions from 1 to n, including vertical lines and bands.
    xticks, yticks : sequences, optional
        Tick positions on each axis.
    xlim, ylim : pairs, optional
        Limits for each axis.
    legend : bool
        Show a framed legend below the plot for labeled artists.
    ax : matplotlib.axes.Axes, optional
        Target axes. A new figure is created when omitted.
    **line_kwargs
        Additional ax.plot properties for the main series. Per-artist
        properties take precedence over defaults.

    Returns
    -------
    fig, ax : Figure, Axes
        Matplotlib figure and axes for further editing.
    """
    if not isinstance(df, pd.DataFrame) or df.empty:
        raise ValueError("Se requiere un DataFrame con observaciones.")
    additional = additional or {}
    for name in [column, *additional]:
        if name not in df.columns:
            raise ValueError(f"La columna '{name}' no existe en el DataFrame.")
    if column in additional:
        raise ValueError("La columna principal no debe repetirse en additional.")

    if ax is None:
        fig, ax = plt.subplots(figsize=figsize, facecolor="white", layout="constrained")
    else:
        fig = ax.figure

    ax.set_facecolor(SOFTBLUE)
    ax.set_axisbelow(True)
    ax.grid(True, color="#D3D3D3", linewidth=0.6, alpha=0.35)

    time = df.index if use_index else np.arange(1, len(df) + 1)
    if isinstance(time, pd.PeriodIndex):
        time = time.to_timestamp()
    series_defaults = dict(linestyle="-", linewidth=linewidth, alpha=alpha, zorder=3)
    for name, style in {column: line_kwargs, **additional}.items():
        if not isinstance(style, dict):
            style = {"color": style}
        defaults = dict(series_defaults, label=name)
        if name == column:
            defaults["color"] = color
        options = mpl.cbook.normalize_kwargs(style, mpl.lines.Line2D)
        ax.plot(time, df[name], **(defaults | options))

    band_defaults = dict(edgecolor="none", alpha=band_alpha, zorder=1)
    for bands, span in ((yband, ax.axhspan), (xband, ax.axvspan)):
        for (start, end), style in _bands(bands):
            if span == ax.axvspan:
                start, end = _x_position(start, time), _x_position(end, time)
            options = mpl.cbook.normalize_kwargs(style, mpl.patches.Patch)
            # Matplotlib color would also override the band edge.
            options.setdefault("facecolor", options.pop("color", band_color))
            span(start, end, **(band_defaults | options))

    line_defaults = dict(color=MAINBLUE, linestyle="-", linewidth=1.2, zorder=4)
    for references, draw in ((levels, ax.axhline), (verticals, ax.axvline)):
        for value, style in (references or {}).items():
            position = float(value) if draw == ax.axhline else _x_position(value, time)
            options = mpl.cbook.normalize_kwargs(style, mpl.lines.Line2D)
            if draw == ax.axhline:
                label = options.get("label")
                if options.pop("show_value", "label" not in options):
                    number = Decimal(str(value)).quantize(Decimal("0.01"), rounding=ROUND_DOWN)
                    options["label"] = f"{label} ({number})" if label else str(number)
            else:
                options.setdefault("label", str(value))
            draw(position, **(line_defaults | options))

    for spine in ax.spines.values():
        spine.set_visible(False)
    for endpoint in [(1, 0), (0, 1)]:
        ax.annotate(
            "", xy=endpoint, xytext=(0, 0), xycoords="axes fraction",
            arrowprops=dict(arrowstyle="->", color="black", linewidth=1.2,
                            mutation_scale=15, shrinkA=0, shrinkB=0),
            annotation_clip=False, zorder=6,
        )

    ax.set_xlabel(xlabel, fontsize=13, labelpad=8)
    ax.set_ylabel(column if ylabel is None else ylabel, fontsize=13, labelpad=10)
    if title:
        ax.set_title(title, fontsize=15, color=MAINBLUE, pad=12)
    if xticks is not None:
        ax.set_xticks(xticks)
    if yticks is not None:
        ax.set_yticks(yticks)
    if xlim is not None:
        ax.set_xlim(xlim)
    elif not use_index:
        ax.set_xlim(0, len(df) * 1.015)
    if ylim is not None:
        ax.set_ylim(ylim)

    ax.tick_params(axis="both", direction="inout", length=6, width=0.7,
                   color="#777777", labelsize=13, pad=5)
    for tick in ax.get_xticklabels() + ax.get_yticklabels():
        tick.set_fontfamily("STIXGeneral")
    if legend:
        # Leave room for ticks and the horizontal axis label.
        anchor = mpl.transforms.offset_copy(
            ax.transAxes, fig=fig, y=-46 if xlabel else -25, units="points"
        )
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, 0),
                  bbox_transform=anchor, ncols=3, fontsize=11, handlelength=3,
                  frameon=True, facecolor="white", edgecolor="#B0B0B0", framealpha=1)
    return fig, ax


def ts_cv_errors(cv_df, horizon_df, metrics=("RMSE", "MAE"), *,
                 ylabel="Error", time_unit="periodos", show_mean=True,
                 sharey=True, figsize=(15, 5), legend=True):
    """Grafica errores por ventana y por horizonte en dos paneles.

    cv_df y horizon_df son las tablas de time_series_cv con by_horizon=True.
    metrics admite nombres de columnas o un diccionario de estilos de línea
    de Matplotlib por métrica. ylabel indica las unidades del error y
    time_unit las del horizonte. show_mean añade al primer panel la media
    aritmética de la primera métrica entre ventanas, sin ponderar por tamaño.
    sharey comparte la escala vertical, figsize fija el tamaño en pulgadas
    y legend controla ambas leyendas. Devuelve (fig, axes) sin llamar a show.
    """
    if isinstance(metrics, str):
        metrics = [metrics]
    names = list(metrics)
    if not names or len(set(names)) != len(names):
        raise ValueError("Selecciona al menos una métrica y evita nombres repetidos.")
    for table in (cv_df, horizon_df):
        if not isinstance(table, pd.DataFrame) or table.empty:
            raise ValueError("Se requieren dos DataFrames con observaciones.")
        for name in names:
            if name not in table or not pd.api.types.is_numeric_dtype(table[name]):
                raise ValueError(f"Se requiere la columna numérica '{name}' en ambas tablas.")

    palette = (MAINBLUE, ORANGE, TEAL, DARKBLUE, CODEGREEN, DARKGRAY)
    styles = {}
    for i, name in enumerate(names):
        style = metrics[name] if isinstance(metrics, dict) else {}
        if not isinstance(style, dict):
            style = {"color": style}
        defaults = dict(color=palette[i % len(palette)], marker="o",
                        linestyle="--" if i % 2 else "-", linewidth=1.8)
        styles[name] = defaults | mpl.cbook.normalize_kwargs(style, mpl.lines.Line2D)

    first = names[0]
    primary = styles.pop(first)
    levels = {}
    if show_mean:
        mean = cv_df[first].mean()
        if pd.notna(mean) and np.isfinite(mean):
            levels[mean] = dict(color=RED, linestyle="--", linewidth=1.2,
                                label=f"{first} promedio")

    fig, axes = plt.subplots(1, 2, figsize=figsize, sharey=sharey,
                             facecolor="white", layout="constrained")
    panels = (
        (cv_df, "Error por ventana de validación", "Ventana de validación"),
        (horizon_df, "Error por horizonte de pronóstico",
         f"Horizonte de pronóstico ({time_unit})"),
    )
    for i, (table, title, xlabel) in enumerate(panels):
        stride = max(1, (len(table) + 11) // 12)
        ts_series(table, column=first, additional=styles, ax=axes[i],
                  levels=levels if i == 0 else None, use_index=True,
                  title=title, xlabel=xlabel, ylabel="" if i and sharey else ylabel,
                  xticks=table.index[::stride], legend=legend, **primary)
    return fig, axes
