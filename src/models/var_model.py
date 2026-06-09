"""Modelo vectorial autorregresivo para pronóstico multivariado.

A diferencia de los modelos univariados, el VAR aprovecha que el precio de una
materia prima puede ayudar a predecir el de otra. Las pruebas de causalidad de
Granger sobre estas series muestran que Y está influida por X y por Z, mientras
que X y Z no se benefician de las demás. Por eso este modelo se reserva para Y,
donde el enfoque multivariado reduce el error de forma sustancial frente al
ARIMA univariado.

El modelo se ajusta sobre las diferencias del logaritmo de las tres series, que
son estacionarias, y selecciona el número de rezagos por AIC. El pronóstico se
reconstruye a nivel de precio acumulando las diferencias proyectadas. Los
intervalos no son analíticos sino que se obtienen por simulación Monte Carlo,
propagando la covarianza de las innovaciones a través de la recursión del VAR.
Esto produce bandas bien calibradas y coherentes con el resto del pipeline, que
también cuantifica la incertidumbre por simulación.

La interfaz es univariada por compatibilidad con el patrón Strategy. El modelo
recibe el marco multivariado completo en el constructor y, al ajustarse sobre
una serie objetivo, usa el índice de esa serie para recortar el marco al mismo
tramo de entrenamiento, lo que evita cualquier fuga de información durante el
backtesting.
"""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
from statsmodels.tsa.api import VAR

from src.logger import get_logger
from src.models.base import BaseForecastModel

logger = get_logger(__name__)

_MAX_LAGS = 3
_N_SIM = 5000
_MIN_ROWS = 20


class VarModel(BaseForecastModel):
    """VAR sobre diferencias del logaritmo con intervalos por Monte Carlo.

    Args:
        target: Columna que se quiere pronosticar.
        frame: Marco con todas las series del sistema multivariado.
        max_lags: Cota superior de rezagos para la selección por criterio de
            información.
        ic: Criterio de información para elegir el orden ('aic' o 'bic'). El BIC
            penaliza con más fuerza el sobreajuste y tiende a órdenes más cortos.
        n_sim: Número de trayectorias Monte Carlo para los intervalos.
        random_state: Semilla para reproducibilidad.
    """

    def __init__(
        self,
        target: str,
        frame: pd.DataFrame,
        max_lags: int = _MAX_LAGS,
        ic: str = "aic",
        n_sim: int = _N_SIM,
        random_state: int = 42,
    ) -> None:
        self.target = target
        self.frame = frame
        self.max_lags = max_lags
        self.ic = ic
        self.n_sim = n_sim
        self.random_state = random_state
        self._cols = list(frame.columns)
        self._tpos = self._cols.index(target)
        self._fitted = False
        self._series: pd.Series | None = None

    def fit(self, series: pd.Series) -> "VarModel":
        """Ajusta el VAR sobre el tramo de entrenamiento de la serie objetivo.

        El recorte del marco al último índice de la serie garantiza que el
        modelo solo vea información disponible en el origen de la predicción.
        """
        series = series.dropna()
        self._series = series

        end = series.index[-1]
        train = self.frame.loc[:end].dropna()
        positive = bool((train > 0).all().all())

        self._last_level = np.log(train.iloc[-1].to_numpy(dtype=float)) if positive else None
        self._fitted = False

        # La dispersión de las diferencias del objetivo alimenta el respaldo de
        # caminata aleatoria, que siempre debe estar disponible.
        if positive:
            tdiff = np.log(train[self.target]).diff().dropna()
            self._fallback_std = float(tdiff.std(ddof=1)) if len(tdiff) > 1 else 0.0
        else:
            self._fallback_std = 0.0

        if not positive or len(train) < _MIN_ROWS:
            return self

        diff = np.log(train).diff().dropna()
        try:
            with warnings.catch_warnings():
                warnings.filterwarnings("ignore")
                res = VAR(diff).fit(maxlags=self.max_lags, ic=self.ic)
            self._k = int(res.k_ar)  # puede ser 0: diferencias tipo ruido blanco
            self._coefs = res.coefs
            self._intercept = res.params.to_numpy()[0].astype(float)
            self._chol = np.linalg.cholesky(res.sigma_u.to_numpy())
            self._hist = [diff.to_numpy()[-i].astype(float) for i in range(1, self._k + 1)]
            self._fitted = True
            logger.info(
                "VAR(%d) ajustado para '%s' sobre %d series  n=%d",
                self._k, self.target, len(self._cols), len(diff),
            )
        except Exception as exc:
            logger.warning("VAR no convergió para '%s' (%s). Se usa respaldo.", self.target, exc)

        return self

    def predict(self, horizon: int, confidence_level: float) -> pd.DataFrame:
        """Proyecta la serie objetivo con intervalos por simulación.

        Args:
            horizon: Número de pasos (meses) a proyectar.
            confidence_level: Nivel de confianza para los intervalos.

        Returns:
            DataFrame con columnas mean, lower y upper indexado por fecha.
        """
        if self._series is None:
            raise RuntimeError("Llame a fit() antes de predict().")

        index = _future_index(self._series, horizon)
        alpha_half = (1 - confidence_level) / 2

        if not self._fitted:
            return self._fallback_forecast(horizon, alpha_half, index)

        try:
            rng = np.random.default_rng(self.random_state)
            n = len(self._cols)
            sims = np.zeros((self.n_sim, horizon))

            base_last = self._last_level.copy()
            for s in range(self.n_sim):
                buf = [h.copy() for h in self._hist]
                level = base_last.copy()
                for step in range(horizon):
                    mu = self._intercept.copy()
                    for lag in range(self._k):
                        mu = mu + self._coefs[lag] @ buf[lag]
                    dval = mu + self._chol @ rng.standard_normal(n)
                    buf = [dval] + buf[:-1]
                    level = level + dval
                    sims[s, step] = level[self._tpos]

            price = np.exp(sims)
            return pd.DataFrame(
                {
                    "mean": price.mean(axis=0),
                    "lower": np.quantile(price, alpha_half, axis=0),
                    "upper": np.quantile(price, 1 - alpha_half, axis=0),
                },
                index=index,
            )
        except Exception as exc:
            logger.warning("Simulación VAR falló para '%s' (%s). Se usa respaldo.", self.target, exc)
            return self._fallback_forecast(horizon, alpha_half, index)

    def _fallback_forecast(self, horizon, alpha_half, index) -> pd.DataFrame:
        """Caminata aleatoria con incertidumbre creciente como raíz del paso."""
        from scipy import stats

        last_price = float(self._series.iloc[-1])
        z = float(stats.norm.ppf(1 - alpha_half))
        steps = np.arange(1, horizon + 1)
        widen = self._fallback_std * np.sqrt(steps)
        mean = np.full(horizon, last_price)
        return pd.DataFrame(
            {
                "mean": mean,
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
