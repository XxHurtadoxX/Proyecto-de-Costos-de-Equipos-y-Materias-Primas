"""Modelo de corrección de error vectorial (VECM) para series cointegradas.

Las tres materias primas comparten relaciones de equilibrio de largo plazo: la
prueba de la traza de Johansen sobre el sistema en logaritmo rechaza la ausencia
de cointegración en todos los niveles (rango >= 2 al 95%, tanto en frecuencia
mensual como diaria). Para un sistema cointegrado, el modelo correcto no es un
ARIMA univariado ni un VAR en diferencias, sino un VECM, que separa la dinámica
de corto plazo de la relación de equilibrio de largo plazo y la incorpora a
través del término de corrección de error.

Ese término es la clave del comportamiento del pronóstico: cuando una serie se
desvía del equilibrio, una fuerza la atrae de vuelta, lo que introduce curvatura
estructural en el horizonte en lugar de la línea plana del paseo aleatorio. El
backtesting de origen móvil mostró que, para Z, el VECM mejora a la vez el punto
(MASE y MAPE), el intervalo (CRPS y Winkler) y la planitud, por lo que se adopta
para esa serie en el pronóstico mensual. A frecuencia diaria, donde el VAR en
diferencias colapsa en una recta, el VECM multiplica la curvatura de las tres
series y por eso se usa para todas en el horizonte diario.

Los coeficientes de ajuste estimados son coherentes con la estructura del
sistema: Y tiene la velocidad de ajuste más baja (es débilmente exógena, el
ancla que fija el equilibrio), mientras que X y Z son las que revierten hacia
él. Esto concuerda con que Y es la variable estructural dominante. Los intervalos
provienen de la varianza analítica del error de pronóstico del VECM, reexpresada
a la escala de precio.

La interfaz es univariada por compatibilidad con el patrón Strategy. El modelo
recibe el marco multivariado completo en el constructor y, al ajustarse sobre
una serie objetivo, recorta el marco al mismo tramo de entrenamiento para no
filtrar información futura durante el backtesting.
"""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
from statsmodels.tsa.vector_ar.vecm import VECM, select_coint_rank

from src.logger import get_logger
from src.models.base import BaseForecastModel

logger = get_logger(__name__)

_K_AR_DIFF = 1
_MIN_ROWS = 24


class VecmModel(BaseForecastModel):
    """VECM sobre el sistema de precios en logaritmo con intervalos analíticos.

    Args:
        target: Columna que se quiere pronosticar.
        frame: Marco con todas las series del sistema cointegrado.
        k_ar_diff: Número de rezagos en diferencias del VECM.
        coint_rank: Rango de cointegración. Si es None se selecciona por la
            prueba de la traza de Johansen.
        deterministic: Términos deterministas del VECM ('ci' = constante dentro
            de la relación de cointegración).
    """

    def __init__(
        self,
        target: str,
        frame: pd.DataFrame,
        k_ar_diff: int = _K_AR_DIFF,
        coint_rank: int | None = None,
        deterministic: str = "ci",
    ) -> None:
        self.target = target
        self.frame = frame
        self.k_ar_diff = k_ar_diff
        self.coint_rank = coint_rank
        self.deterministic = deterministic
        self._cols = list(frame.columns)
        self._tpos = self._cols.index(target)
        self._res = None
        self._fitted = False
        self._series: pd.Series | None = None
        self._fallback_std = 0.0

    def fit(self, series: pd.Series) -> "VecmModel":
        """Ajusta el VECM sobre el tramo de entrenamiento de la serie objetivo."""
        series = series.dropna()
        self._series = series

        end = series.index[-1]
        train = self.frame.loc[:end].dropna()
        positive = bool((train > 0).all().all())

        if positive:
            tdiff = np.log(train[self.target]).diff().dropna()
            self._fallback_std = float(tdiff.std(ddof=1)) if len(tdiff) > 1 else 0.0

        self._fitted = False
        if not positive or len(train) < _MIN_ROWS:
            return self

        log_train = np.log(train)
        n = log_train.shape[1]
        try:
            rank = self.coint_rank
            if rank is None:
                with warnings.catch_warnings():
                    warnings.filterwarnings("ignore")
                    sel = select_coint_rank(
                        log_train, det_order=0, k_ar_diff=self.k_ar_diff, signif=0.05
                    )
                rank = int(sel.rank)
            rank = int(min(max(rank, 1), n - 1))

            with warnings.catch_warnings():
                warnings.filterwarnings("ignore")
                self._res = VECM(
                    log_train,
                    k_ar_diff=self.k_ar_diff,
                    coint_rank=rank,
                    deterministic=self.deterministic,
                ).fit()
            self._rank = rank
            self._fitted = True
            logger.info(
                "VECM(k_ar_diff=%d, rango=%d) ajustado para '%s'  n=%d",
                self.k_ar_diff, rank, self.target, len(log_train),
            )
        except Exception as exc:
            logger.warning("VECM no convergió para '%s' (%s). Se usa respaldo.", self.target, exc)

        return self

    def predict(self, horizon: int, confidence_level: float) -> pd.DataFrame:
        """Proyecta la serie objetivo con intervalos analíticos del VECM."""
        if self._series is None:
            raise RuntimeError("Llame a fit() antes de predict().")

        index = _future_index(self._series, horizon)
        alpha_half = (1 - confidence_level) / 2

        if not self._fitted:
            return self._fallback_forecast(horizon, alpha_half, index)

        try:
            point, lower, upper = self._res.predict(steps=horizon, alpha=1 - confidence_level)
            j = self._tpos
            return pd.DataFrame(
                {
                    "mean": np.exp(point[:, j]),
                    "lower": np.exp(lower[:, j]),
                    "upper": np.exp(upper[:, j]),
                },
                index=index,
            )
        except Exception as exc:
            logger.warning("Pronóstico VECM falló para '%s' (%s). Se usa respaldo.", self.target, exc)
            return self._fallback_forecast(horizon, alpha_half, index)

    def _fallback_forecast(self, horizon, alpha_half, index) -> pd.DataFrame:
        """Caminata aleatoria con incertidumbre creciente como raíz del paso."""
        from scipy import stats

        last_price = float(self._series.iloc[-1])
        z = float(stats.norm.ppf(1 - alpha_half))
        steps = np.arange(1, horizon + 1)
        widen = self._fallback_std * np.sqrt(steps)
        return pd.DataFrame(
            {
                "mean": np.full(horizon, last_price),
                "lower": last_price * np.exp(-z * widen),
                "upper": last_price * np.exp(z * widen),
            },
            index=index,
        )


def _future_index(series: pd.Series, horizon: int) -> pd.DatetimeIndex:
    """Construye el índice de fechas futuras respetando la frecuencia mensual."""
    freq = series.index.freq or pd.infer_freq(series.index) or "MS"
    last = series.index[-1]
    return pd.date_range(start=last, periods=horizon + 1, freq=freq)[1:]
