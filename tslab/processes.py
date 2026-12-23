"""Simulación y propiedades teóricas de procesos estocásticos."""

from statistics import NormalDist

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from . import colors, plots
from .utils import extend_index


class GaussianWhiteNoise:
    """
    Proceso de ruido blanco gaussiano con nivel constante.

    Parámetros
    ----------
    sigma : float, default 1.0
        Desviación estándar del proceso.
    seed : int, opcional
        Semilla para la generación de números aleatorios.
    mu : float, default 0.0
        Nivel constante que se suma al ruido y determina la media del proceso.
    """

    def __init__(self, sigma=1.0, seed=None, mu=0.0):

        if not np.isfinite(sigma) or sigma <= 0:
            raise ValueError("Sigma debe ser estrictamente positiva.")

        if not np.isfinite(mu):
            raise ValueError("Mu debe ser finito.")

        self.mu = mu
        self.sigma = sigma
        self.seed = seed
        self.rng = np.random.default_rng(seed)

    # Propiedades teóricas

    @property
    def mean(self):
        """Media teórica del proceso."""
        return self.mu

    @property
    def variance(self):
        """Varianza teórica del proceso."""
        return self.sigma**2

    # Simulación del proceso

    def simulate(self, n, index=None, name="WhiteNoise"):
        """
        Genera una realización del proceso.

        Parámetros
        ----------
        n : int
            Número de observaciones.
        index : array-like, opcional
            Índice temporal.
        name : str
            Nombre de la columna resultante.

        Retorna
        -------
        pandas.DataFrame
            Realización del proceso.
        """

        if not isinstance(n, (int, np.integer)) or n < 1:
            raise ValueError("n debe ser un entero positivo.")

        if index is None:
            index = pd.RangeIndex(start=1, stop=n+1, name="t")

        if len(index) != n:
            raise ValueError("El índice debe tener longitud n.")

        x = self.rng.normal(
            loc=self.mean,
            scale=self.sigma,
            size=n
        )

        return pd.DataFrame({name: x}, index=index)

    # Funciones teóricas

    def acov(self, k):
        """
        Función de autocovarianza teórica.

        k : int o array-like
            Rezago individual o arreglo de rezagos.
        """

        k = np.asarray(k)

        return self.variance * (k == 0)

    def acf(self, k):
        """
        Función de autocorrelación teórica.

        k : int o array-like
            Rezago individual o arreglo de rezagos.
        """

        k = np.asarray(k)

        return 1.0 * (k == 0)

    def pacf(self, k):
        """
        Función de autocorrelación parcial teórica.

        k : int o array-like
            Rezago individual o arreglo de rezagos no negativos.
        """

        k = np.asarray(k)

        if np.any(k < 0):
            raise ValueError("Los rezagos deben ser no negativos.")

        return 1.0 * (k == 0)

    # Método auxiliar de visualización

    def _plot_stem(
            self,
            ax,
            lags,
            values,
            title,
            ylabel,
            color,
            marker,
            markersize,
            linewidth,
            ylim
        ):
        """Representa una función discreta mediante líneas verticales."""

        # Fondo y cuadrícula
        ax.set_facecolor(colors.SOFTBLUE)
        ax.set_axisbelow(True)

        ax.grid(
            True,
            color="#D3D3D3",
            linewidth=0.6,
            alpha=0.35
        )

        # Línea de referencia
        ax.axhline(
            0,
            color="black",
            linewidth=0.9,
            zorder=2
        )

        # Líneas verticales
        ax.vlines(
            lags,
            0,
            values,
            color=color,
            linewidth=linewidth,
            zorder=3
        )

        # Marcadores
        ax.plot(
            lags,
            values,
            linestyle="none",
            marker=marker,
            color=color,
            markersize=markersize,
            zorder=4
        )

        # Título y etiquetas
        ax.set_title(
            title,
            fontsize=15,
            color=colors.MAINBLUE,
            pad=12
        )

        ax.set_xlabel(
            r"Rezago ($k$)",
            fontsize=13,
            labelpad=8
        )

        ax.set_ylabel(
            ylabel,
            fontsize=14,
            labelpad=10
        )

        # Límites de los ejes
        ax.set_xlim(lags.min() - 0.5, lags.max() + 0.5)

        if ylim is not None:
            ax.set_ylim(*ylim)

        # Distribución de las etiquetas
        step = max(1, int(np.ceil((len(lags)-1) / 20)))

        ticks = lags[lags % step == 0]
        ax.set_xticks(ticks)

        # Eliminar bordes
        for spine in ax.spines.values():
            spine.set_visible(False)

        # Ejes con flechas
        for endpoint in [(1, 0), (0, 1)]:

            ax.annotate(
                "",
                xy=endpoint,
                xytext=(0, 0),
                xycoords="axes fraction",
                arrowprops=dict(
                    arrowstyle="->",
                    color="black",
                    linewidth=1.2,
                    mutation_scale=15,
                    shrinkA=0,
                    shrinkB=0
                ),
                annotation_clip=False,
                zorder=6
            )

        # Estilo de las marcas
        ax.tick_params(
            axis="both",
            direction="inout",
            length=6,
            width=0.7,
            color="#777777",
            labelsize=12,
            pad=5
        )

        for tick in ax.get_xticklabels() + ax.get_yticklabels():
            tick.set_fontfamily("STIXGeneral")

        return ax

    # Gráfica de la función de autocovarianza

    def plot_acov(
            self,
            nlags=20,
            figsize=(15, 5),
            color=colors.MAINBLUE,
            marker="o",
            markersize=6,
            linewidth=1.5,
            ylim=None,
            symmetric=True,
            ax=None
        ):
        """
        Grafica la función de autocovarianza teórica.

        Parámetros
        ----------
        nlags : int
            Rezago máximo.
        figsize : tuple
            Dimensiones de la figura.
        color : str
            Color de las líneas y marcadores.
        marker : str
            Tipo de marcador.
        markersize : float
            Tamaño de los marcadores.
        linewidth : float
            Grosor de las líneas.
        ylim : tuple, opcional
            Límites del eje vertical.
        symmetric : bool
            Incluye rezagos positivos y negativos.
        ax : matplotlib.axes.Axes, opcional
            Eje sobre el que se realizará la gráfica.

        Retorna
        -------
        fig, ax
            Figura y eje de Matplotlib.
        """

        if not isinstance(nlags, (int, np.integer)) or nlags < 1:
            raise ValueError("nlags debe ser un entero positivo.")

        if symmetric:
            lags = np.arange(-nlags, nlags + 1)
        else:
            lags = np.arange(0, nlags + 1)

        if ax is None:
            fig, ax = plt.subplots(
                figsize=figsize,
                facecolor="white",
                layout="constrained"
            )
        else:
            fig = ax.figure

        if ylim is None:
            ylim = (
                -0.15 * self.variance,
                1.15 * self.variance
            )

        self._plot_stem(
            ax=ax,
            lags=lags,
            values=self.acov(lags),
            title="Función de autocovarianza teórica",
            ylabel=r"$\gamma(k)$",
            color=color,
            marker=marker,
            markersize=markersize,
            linewidth=linewidth,
            ylim=ylim
        )

        return fig, ax

    # Gráficas de las funciones ACF y PACF

    def plot_acf_pacf(
            self,
            nlags=20,
            figsize=(15, 5),
            color=colors.MAINBLUE,
            marker="o",
            markersize=6,
            linewidth=1.5,
            ylim=(-0.2, 1.1),
            include_zero=True
        ):
        """
        Grafica las funciones teóricas ACF y PACF.

        Parámetros
        ----------
        nlags : int
            Rezago máximo.
        figsize : tuple
            Dimensiones de la figura.
        color : str
            Color de las líneas y marcadores.
        marker : str
            Tipo de marcador.
        markersize : float
            Tamaño de los marcadores.
        linewidth : float
            Grosor de las líneas.
        ylim : tuple
            Límites del eje vertical.
        include_zero : bool
            Incluye el rezago cero.

        Retorna
        -------
        fig, axes
            Figura y arreglo de ejes de Matplotlib.
        """

        if not isinstance(nlags, (int, np.integer)) or nlags < 1:
            raise ValueError("nlags debe ser un entero positivo.")

        start = 0 if include_zero else 1
        lags = np.arange(start, nlags + 1)

        fig, axes = plt.subplots(
            nrows=1,
            ncols=2,
            figsize=figsize,
            sharey=True,
            facecolor="white",
            layout="constrained"
        )

        # Función de autocorrelación
        self._plot_stem(
            ax=axes[0],
            lags=lags,
            values=self.acf(lags),
            title="Función de autocorrelación teórica",
            ylabel=r"$\rho(k)$",
            color=color,
            marker=marker,
            markersize=markersize,
            linewidth=linewidth,
            ylim=ylim
        )

        # Función de autocorrelación parcial
        self._plot_stem(
            ax=axes[1],
            lags=lags,
            values=self.pacf(lags),
            title="Función de autocorrelación parcial teórica",
            ylabel=r"$\phi_{kk}$",
            color=color,
            marker=marker,
            markersize=markersize,
            linewidth=linewidth,
            ylim=ylim
        )

        return fig, axes


class RandomWalk:
    """Caminata gaussiana con incrementos independientes.

    x0 es el valor determinista en t=0. Cada incremento tiene media drift
    y desviación estándar sigma. La semilla seed permite reproducir la
    secuencia de realizaciones. Con drift=0 se obtiene la caminata sin deriva.
    """

    def __init__(self, x0=0, sigma=1, drift=0, seed=None):
        if not np.isfinite(x0):
            raise ValueError("El valor inicial debe ser finito.")
        self.x0 = float(x0)
        self._increments = GaussianWhiteNoise(sigma=sigma, seed=seed, mu=drift)

    @property
    def sigma(self):
        """Desviación estándar de los incrementos."""
        return self._increments.sigma

    @property
    def drift(self):
        """Deriva por periodo."""
        return self._increments.mean

    def simulate(self, n, index=None, name="RandomWalk"):
        """Genera n valores desde t=1 en la columna name, con índice opcional index."""
        increments = self._increments.simulate(n, index=index, name=name)
        return self.x0 + increments.cumsum()

    @staticmethod
    def _time(t):
        """Valida instantes discretos individuales o arreglos de instantes."""
        t = np.asarray(t)
        if t.dtype.kind not in "iu" or np.any(t < 0):
            raise ValueError("Los instantes deben ser enteros no negativos.")
        return t.astype(float)

    def mean(self, t):
        """Media teórica en el instante t."""
        return self.x0 + self.drift * self._time(t)

    def variance(self, t):
        """Varianza teórica en el instante t."""
        return self.sigma**2 * self._time(t)

    def acov(self, t, s):
        """Autocovarianza teórica entre los instantes t y s."""
        return self.sigma**2 * np.minimum(self._time(t), self._time(s))

    def acf(self, t, s):
        """Autocorrelación entre t y s. Es indefinida en t=0 o s=0."""
        t, s = self._time(t), self._time(s)
        if np.any(t == 0) or np.any(s == 0):
            raise ValueError("La autocorrelación requiere instantes positivos.")
        return np.sqrt(np.minimum(t, s) / np.maximum(t, s))

    def forecast(self, df, Xt="RandomWalk", h=1, freq=None, confidence=0.95,
                 forecast_only=False):
        """Pronostica h periodos desde el último valor de df[Xt].

        freq indica el paso del índice. Devuelve solo fechas futuras con
        pronóstico e intervalo puntual de cobertura confidence, suponiendo
        conocidos sigma y drift. forecast_only=True devuelve solo Xt_hat.
        """
        if not isinstance(h, (int, np.integer)) or h < 1:
            raise ValueError("h debe ser un entero positivo.")
        if not 0 < confidence < 1:
            raise ValueError("La cobertura debe estar entre cero y uno.")
        if df.empty or not np.isfinite(df[Xt].iloc[-1]):
            raise ValueError("Se requiere una última observación finita.")
        steps = np.arange(1, h + 1)
        future = extend_index(df.index, h, freq)[-h:]
        prediction = df[Xt].iloc[-1] + steps * self.drift
        result = pd.DataFrame({f"{Xt}_hat": prediction}, index=future)
        if not forecast_only:
            z = -NormalDist().inv_cdf((1 - confidence) / 2)
            margin = z * self.sigma * np.sqrt(steps)
            result[f"{Xt}_lower"] = prediction - margin
            result[f"{Xt}_upper"] = prediction + margin
        return result

    def _plot_dependence(self, s, n, correlation, kwargs):
        """Representa la dependencia respecto a un instante fijo s."""
        for value in (s, n):
            if self._time(value).ndim or value < 1:
                raise ValueError("s y n deben ser enteros positivos.")
        t = np.arange(1 if correlation else 0, n + 1)
        if correlation:
            values, label, title = self.acf(t, s), r"$\rho(t,s)$", "Autocorrelación"
        else:
            values, label, title = self.acov(t, s), r"$\gamma(t,s)$", "Autocovarianza"
        data = pd.DataFrame({label: values}, index=t)
        kwargs.setdefault("title", f"{title} teórica para $s={s}$")
        kwargs.setdefault("xlabel", r"Tiempo ($t$)")
        return plots.ts_series(data, column=label, **kwargs)

    def plot_acov(self, s, n=100, **kwargs):
        """Grafica la autocovarianza para s fijo y t de 0 a n con opciones de ts_series."""
        return self._plot_dependence(s, n, False, kwargs)

    def plot_acf(self, s, n=100, **kwargs):
        """Grafica la autocorrelación para s fijo y t de 1 a n con opciones de ts_series."""
        return self._plot_dependence(s, n, True, kwargs)

    def plot_heatmaps(self, n=100, figsize=(15, 6), cmap="Blues", axes=None):
        """Grafica covarianzas y correlaciones teóricas para t, s de 1 a n.

        n es el número de instantes. Se excluye el origen determinista.
        cmap define la paleta de Matplotlib. Si se proporcionan dos ejes
        en axes, se reutilizan en lugar de crear una figura de tamaño figsize.
        Devuelve la figura y los dos ejes principales.
        """
        if self._time(n).ndim or n < 1:
            raise ValueError("n debe ser un entero positivo.")
        if axes is None:
            fig, axes = plt.subplots(1, 2, figsize=figsize, facecolor="white",
                                     layout="constrained")
        else:
            axes = np.asarray(axes).ravel()
            if len(axes) != 2 or axes[0].figure is not axes[1].figure:
                raise ValueError("Se requieren dos ejes de la misma figura.")
            fig = axes[0].figure

        times = np.arange(1, n + 1)
        ticks = np.unique(np.rint(np.linspace(1, n, min(n, 6))).astype(int))
        panels = (
            (self.acov, "Covarianza teórica", r"$\gamma(t,s)$", self.variance(n)),
            (self.acf, "Correlación teórica", r"$\rho(t,s)$", 1),
        )
        for ax, (function, title, label, maximum) in zip(axes, panels):
            matrix = function(times[:, None], times[None, :])
            ax.grid(False)
            image = ax.imshow(matrix, origin="lower", interpolation="nearest",
                              extent=(0.5, n + 0.5, 0.5, n + 0.5),
                              cmap=cmap, vmin=0, vmax=maximum)
            ax.set_title(title, color=colors.MAINBLUE, fontsize=15, pad=12)
            ax.set_xlabel(r"Tiempo ($s$)", fontsize=13)
            ax.set_ylabel(r"Tiempo ($t$)", fontsize=13)
            ax.set_xticks(ticks)
            ax.set_yticks(ticks)
            for spine in ax.spines.values():
                spine.set_color("#B0B0B0")
                spine.set_linewidth(0.6)
            bar = fig.colorbar(image, ax=ax, pad=0.03, fraction=0.046)
            bar.set_label(label, fontsize=14)
        return fig, axes
