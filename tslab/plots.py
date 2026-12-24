"""Time series plots, reference lines and bands."""

from decimal import Decimal, ROUND_DOWN
from statistics import NormalDist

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


def _y_bound(df, value):
    """Resolve a constant or a numeric column for a varying band."""
    if not isinstance(value, str):
        return value
    if value not in df.columns:
        raise ValueError(f"La columna '{value}' de yband no existe en el DataFrame.")
    if not pd.api.types.is_numeric_dtype(df[value]):
        raise ValueError(f"La columna '{value}' de yband debe ser numérica.")
    return df[value].to_numpy(dtype=float, na_value=np.nan)


def _x_position(value, time):
    """Parse date strings using the time axis timezone."""
    if isinstance(time, pd.DatetimeIndex) and isinstance(value, str):
        return pd.Timestamp(value, tz=time.tz)
    return value


def _plot_axes(ax, figsize):
    """Prepara el fondo y la cuadrícula del panel."""
    if ax is None:
        fig, ax = plt.subplots(figsize=figsize, facecolor="white", layout="constrained")
    else:
        fig = ax.figure

    ax.set_facecolor(SOFTBLUE)
    ax.set_axisbelow(True)
    ax.grid(True, color="#D3D3D3", linewidth=0.6, alpha=0.35)
    return fig, ax


def _format_axes(fig, ax, title, xlabel, ylabel, xticks, yticks, xlim, ylim, legend):
    """Aplica el estilo editorial a los ejes, las etiquetas y la leyenda."""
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
    ax.set_ylabel(ylabel, fontsize=13, labelpad=10)
    if title:
        ax.set_title(title, fontsize=15, color=MAINBLUE, pad=12)
    if xticks is not None:
        ax.set_xticks(xticks)
    if yticks is not None:
        ax.set_yticks(yticks)
    if xlim is not None:
        ax.set_xlim(xlim)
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


def _histogram_data(df, config):
    """Selecciona trayectorias completas o una fila entre realizaciones."""
    if config is None:
        return df, {}
    if not isinstance(config, dict):
        raise TypeError("vertical_histogram debe ser un diccionario.")
    if "k" in config and not isinstance(config["k"], dict):
        style = config.copy()
        k = style.pop("k")
        if isinstance(k, bool) or not isinstance(k, (int, np.integer)):
            raise TypeError("k debe ser una posición entera de iloc.")
        if not -len(df) <= k < len(df):
            raise IndexError("La posición k está fuera del DataFrame.")
        columns = style.pop("columns", None)
        if columns is None:
            columns = df.select_dtypes(include="number").columns
        elif isinstance(columns, str):
            columns = [columns]
        values = df.iloc[k].loc[list(columns)].dropna()
        if values.empty:
            raise ValueError("No hay valores disponibles en la posición seleccionada.")
        return pd.DataFrame({"values": values.to_numpy(dtype=float)}), {"values": style}
    if not all(isinstance(style, dict) for style in config.values()):
        raise TypeError("Se requiere un diccionario de estilos por columna.")
    if len({style.get("stat", "count") for style in config.values()}) > 1:
        raise ValueError("Los histogramas deben compartir la misma escala stat.")
    return df, config


def _vertical_histogram(ax, df, histograms):
    """Añade un panel lateral con el mismo eje vertical que la serie."""
    import seaborn as sns
    from mpl_toolkits.axes_grid1 import make_axes_locatable

    side = make_axes_locatable(ax).append_axes("right", size="25%", pad=0, sharey=ax)
    _plot_axes(side, None)
    defaults = dict(color=MAINBLUE, bins="auto", alpha=0.5, kde=True,
                    stat="count", edgecolor="white", linewidth=0.5)
    labels = {"count": "Frecuencia", "density": "Densidad", "percent": "Porcentaje",
              "frequency": "Frecuencia", "probability": "Probabilidad",
              "proportion": "Proporción"}
    for name, style in histograms.items():
        options = defaults | style
        sns.histplot(data=df, y=name, ax=side, **options)
    side.tick_params(axis="y", left=False, labelleft=False)
    side.xaxis.set_major_locator(mpl.ticker.MaxNLocator(nbins=4, prune="lower"))
    _format_axes(ax.figure, side, None, labels[options["stat"]], "",
                 None, None, None, None, False)


def ts_series(
    df,
    column,
    *,
    additional=None,
    vertical_histogram=None,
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
    vertical_histogram : dict, optional
        Map columns to seaborn.histplot options, e.g. {"Xt": {"bins": 30}}.
        Alternatively, {"k": -1, "bins": 15} samples the last row across
        numeric columns. k follows iloc (zero-based, negative from the end).
        Use "columns" to select a subset of realizations.
        Histograms share the vertical axis and use a 4:1 panel ratio.
        KDE is enabled by default. The returned ax remains the main panel.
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
        Either yband bound can also name a numeric column, for example
        yband=("lower", "upper") or yband=(0, "upper"). These bands use
        ax.fill_between on the series time axis and skip missing bounds.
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
    hist_df, histograms = _histogram_data(df, vertical_histogram)
    for name in [column, *additional]:
        if name not in df.columns:
            raise ValueError(f"La columna '{name}' no existe en el DataFrame.")
    for name in histograms:
        if name not in hist_df.columns:
            raise ValueError(f"La columna '{name}' no existe en el DataFrame.")
    if column in additional:
        raise ValueError("La columna principal no debe repetirse en additional.")

    fig, ax = _plot_axes(ax, figsize)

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
            if span == ax.axhspan and (isinstance(start, str) or isinstance(end, str)):
                ax.fill_between(time, _y_bound(df, start), _y_bound(df, end),
                                **(band_defaults | options))
            else:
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

    if histograms:
        _vertical_histogram(ax, hist_df, histograms)
    if xlim is None and not use_index:
        xlim = (0, len(df) * 1.015)
    return _format_axes(fig, ax, title, xlabel, column if ylabel is None else ylabel,
                        xticks, yticks, xlim, ylim, legend)


def _plot_stem(ax, lags, values, title, ylabel, color, marker, markersize,
               linewidth, ylim, *, limit=None):
    """Representa una función discreta mediante líneas verticales."""
    fig, ax = _plot_axes(ax, None)
    ax.axhline(0, color="black", linewidth=0.9, zorder=2)
    outside = np.zeros(len(lags), dtype=bool)
    if limit is not None:
        outside = (lags > 0) & (np.abs(values) > limit)
    for mask, shade in ((~outside, color), (outside, ORANGE)):
        if mask.any():
            ax.vlines(lags[mask], 0, values[mask], color=shade, linewidth=linewidth, zorder=3)
            ax.plot(lags[mask], values[mask], linestyle="none", marker=marker,
                    color=shade, markersize=markersize, zorder=4)

    step = max(1, int(np.ceil((len(lags) - 1) / 20)))
    ticks = lags[lags % step == 0]
    limits = (lags.min() - 0.5, lags.max() + 0.5)
    _format_axes(fig, ax, title, r"Rezago ($k$)", ylabel, ticks, None,
                 limits, ylim, False)
    ax.yaxis.label.set_fontsize(14)
    ax.tick_params(axis="both", labelsize=12)
    return ax


def plot_acf_pacf(acf_df, pacf_df, *, figsize=(15, 5), color=MAINBLUE,
                  marker="o", markersize=6, linewidth=1.5, ylim=None,
                  include_zero=True, sample=True, nobs=None, bartlett=True):
    """Grafica la ACF y la PACF previamente calculadas.

    Cada DataFrame contiene una columna numérica (ACF o PACF) y los
    rezagos como índice entero. include_zero=False omite el rezago cero.
    Con sample=True, nobs es el tamaño de la serie original, sin contar
    el calentamiento. Se muestran bandas puntuales de referencia del 95 %
    con la fórmula de Bartlett para la ACF y límites constantes para la
    PACF. Bartlett requiere todos los rezagos positivos desde 1 hasta el
    máximo. Con bartlett=False ambas bandas son constantes (±1.96/√n).
    Los valores fuera de las bandas se resaltan en naranja.
    Con sample=False se muestran las funciones poblacionales sin bandas.
    Ambos paneles comparten la escala vertical. Devuelve fig, axes.
    """
    if sample:
        if (not isinstance(nobs, (int, np.integer)) or isinstance(nobs, bool)
                or nobs < 1):
            raise ValueError("Con sample=True indica el tamaño de la muestra con nobs=len(ar1_df).")
        base = NormalDist().inv_cdf(0.975) / np.sqrt(nobs)

    panels = []
    for df, column in ((acf_df, "ACF"), (pacf_df, "PACF")):
        if not isinstance(df, pd.DataFrame):
            raise TypeError(f"Se requiere un DataFrame para {column}.")
        if column not in df or not pd.api.types.is_numeric_dtype(df[column]):
            raise ValueError(f"Se requiere la columna numérica '{column}'.")
        if (not pd.api.types.is_integer_dtype(df.index) or df.index.hasnans
                or not df.index.is_unique or (df.index < 0).any()):
            raise ValueError(f"El índice de {column} debe contener rezagos enteros no negativos y únicos.")
        series = df[column].sort_index()
        if not include_zero:
            series = series[series.index != 0]
        if series.empty or not np.isfinite(series.to_numpy(dtype=float, na_value=np.nan)).all():
            raise ValueError(f"Se requieren correlaciones finitas para {column}.")
        lags = series.index.to_numpy(dtype=int)
        values = series.to_numpy(dtype=float)
        limit = None
        if sample:
            limit = np.full(len(lags), base)
            if column == "ACF" and bartlett:
                positive = lags > 0
                if not np.array_equal(lags[positive], np.arange(1, positive.sum() + 1)):
                    raise ValueError("Bartlett requiere los rezagos consecutivos de la ACF desde 1.")
                # Para k solo intervienen las autocorrelaciones de 1 a k-1.
                previous = np.cumsum(values[positive] ** 2)
                limit[lags > 1] *= np.sqrt(1 + 2 * previous[:-1])
        panels.append((lags, values, limit))

    fig, axes = plt.subplots(1, 2, figsize=figsize, sharey=True,
                             facecolor="white", layout="constrained")
    kind = "muestral" if sample else "poblacional"
    titles = (f"Función de autocorrelación {kind}",
              f"Función de autocorrelación parcial {kind}")
    labels = ((r"$\hat{\rho}(k)$", r"$\hat{\phi}_{kk}$") if sample
              else (r"$\rho(k)$", r"$\phi_{kk}$"))
    for ax, (lags, values, limit), title, label in zip(axes, panels, titles, labels):
        if sample and lags[-1] > 0:
            k = lags[lags > 0]
            bounds = limit[lags > 0]
            x = np.r_[k[0] - 0.5, k, k[-1] + 0.5]
            y = np.pad(bounds, 1, mode="edge")
            ax.fill_between(x, -y, y, color=color, alpha=0.16, linewidth=0, zorder=1)
            ax.plot(x, y, x, -y, color=color, linestyle="--", linewidth=1, zorder=2)
        _plot_stem(ax, lags, values, title, label, color, marker, markersize,
                   linewidth, ylim, limit=limit)
    return fig, axes


def scatter(df, x, y, *, color=MAINBLUE, marker="o", s=30, alpha=1.0,
            title=None, xlabel=None, ylabel=None, figsize=(7, 5),
            xticks=None, yticks=None, xlim=None, ylim=None, legend=False,
            ax=None, **kwargs):
    """Grafica dos columnas de df, omitiendo los pares con datos faltantes.

    x e y son los nombres de las columnas horizontal y vertical. color,
    marker, s (área en puntos cuadrados) y alpha controlan los marcadores.
    title, xlabel e ylabel permiten personalizar los textos. xticks, yticks,
    xlim e ylim fijan las marcas y los límites. legend activa la leyenda.
    figsize indica el tamaño en pulgadas si no se proporciona un eje ax.
    kwargs admite opciones de Axes.scatter como label, edgecolors o c.
    Devuelve fig, ax sin mostrar la figura.
    """
    if not isinstance(df, pd.DataFrame):
        raise TypeError("Se requiere un DataFrame.")
    for name in (x, y):
        if name not in df.columns:
            raise ValueError(f"La columna '{name}' no existe en el DataFrame.")
    if not (df[x].notna() & df[y].notna()).any():
        raise ValueError("No hay pares de observaciones completos.")

    fig, ax = _plot_axes(ax, figsize)
    if "c" not in kwargs:
        kwargs["color"] = color
    kwargs.setdefault("label", str(y))
    ax.scatter(df[x], df[y], marker=marker, s=s, alpha=alpha, **kwargs)
    return _format_axes(fig, ax, title, x if xlabel is None else xlabel,
                        y if ylabel is None else ylabel, xticks, yticks,
                        xlim, ylim, legend)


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


def plot_reciprocal_roots(roots, *, title="Raíces recíprocas", figsize=(5, 5.4),
                          ax=None, colors=None, circle_color="#808080",
                          fill_color="#F0FFF0", axis_color="#999999",
                          title_color="black", show_labels=True, show_values=True,
                          precision=3, **kwargs):
    """Grafica 1/z para cada raíz real o compleja z, en el orden recibido.

    roots contiene las raíces originales, por ejemplo np.roots([-phi_2,
    -phi_1, 1]). colors acepta un color o una paleta cíclica. Los kwargs
    adicionales se pasan a ax.scatter (s, marker, edgecolors, alpha...).
    Devuelve fig, ax. Las raíces nulas no tienen recíproca finita.
    """
    z = np.asarray(roots, dtype=complex)
    if z.ndim != 1 or not z.size or not np.isfinite(z).all() or (z == 0).any():
        raise ValueError("Se requiere un vector de raíces finitas distintas de cero.")
    with np.errstate(over="ignore", invalid="ignore"):
        values = 1 / z
    if not np.isfinite(values).all():
        raise ValueError("Las raíces recíprocas deben ser finitas.")
    if sum([colors is not None, "color" in kwargs, "c" in kwargs]) > 1:
        raise ValueError("Usa solo uno de colors, color o c.")
    if colors is None:
        colors = kwargs.pop("color", kwargs.pop("c", ["blue", ORANGE, TEAL, RED, MAINBLUE]))
    palette = mpl.colors.to_rgba_array(colors)
    if not len(palette):
        raise ValueError("La paleta debe contener al menos un color.")
    shades = palette[np.arange(len(z)) % len(palette)]
    if ax is None:
        fig, ax = plt.subplots(figsize=figsize, layout="constrained")
        fig.get_layout_engine().set(h_pad=0.18, w_pad=0.12)
    else:
        fig = ax.figure
    size = max(1.32, 1.25 * np.max(np.abs(values)))
    ax.set(xlim=(-size, size), ylim=(-size, size), aspect="equal")
    ax.set_axis_off()
    ax.set_title(title, fontsize=15, weight="bold", color=title_color, pad=18)
    ax.add_patch(plt.Circle((0, 0), 1, facecolor=fill_color, edgecolor=circle_color,
                            linestyle=(0, (4, 4)), linewidth=1.3, zorder=0))
    for direction, name, offset in [((1, 0), "Re", (10, 0)), ((0, 1), "Im", (14, 4))]:
        end = np.array(direction) * size * 0.96
        ax.annotate("", xy=end, xytext=-end,
                    arrowprops=dict(arrowstyle="->", color=axis_color, lw=1, mutation_scale=16))
        ax.annotate(name, end, xytext=offset, textcoords="offset points",
                    fontsize=15, family="serif", color=axis_color, va="center")
    for point, label, offset in [((0, 0), "0", (-9, -11)), ((1, 0), "1", (2, -12)),
                                 ((-1, 0), "-1", (0, -12)), ((0, 1), "i", (-10, 0)),
                                 ((0, -1), "-i", (-12, 0))]:
        ax.annotate(f"${label}$", point, xytext=offset, textcoords="offset points",
                    ha="center", va="center", fontsize=12)
    style = dict(s=175, color=shades, zorder=4)
    ax.scatter(values.real, values.imag, **(style | kwargs))
    entries = []
    for i, v in enumerate(values):
        symbol = rf"\lambda_{{{i + 1}}}"
        if show_labels:
            above = v.imag > 0 or (v.imag == 0 and i % 2 == 0)
            ax.annotate(f"${symbol}$", (v.real, v.imag), xytext=(0, 12 if above else -12),
                        textcoords="offset points", ha="center", va="bottom" if above else "top",
                        fontsize=14, color=shades[i], zorder=5)
        number = np.format_float_positional(v.real, precision=precision, trim="-")
        if v.imag:
            number += np.format_float_positional(v.imag, precision=precision, trim="-", sign=True) + "i"
        entries.append(f"${symbol}={number}$")
    if show_values:
        lines = ["    ".join(entries[i:i+2]) for i in range(0, len(entries), 2)]
        ax.text(0.5, -0.04, "\n".join(lines), transform=ax.transAxes, ha="center",
                va="top", fontsize=13, linespacing=1.5)
    return fig, ax
