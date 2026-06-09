"""Modelo ARIMA con selección automática de órdenes por criterio AIC.

Se ajusta a frecuencia mensual, que es la que corresponde a la planeación
presupuestal del proyecto. La serie se modela en escala logarítmica porque
los precios son positivos y de varianza creciente, y el backtesting confirmó
que el logaritmo reduce el error frente a trabajar en niveles. La
estacionariedad se evalúa con ADF sobre la serie transformada antes de decidir
cuántas diferencias aplicar, y el orden (p, d, q) que minimiza el AIC se elige
por búsqueda sobre una malla reducida. Mantener la malla pequeña es una
decisión deliberada, dado que ampliarla a órdenes mayores empeoró el
desempeño fuera de muestra por sobreajuste. Los intervalos de confianza son
analíticos y se reexpresan a la escala original con la transformación inversa,
lo que produce bandas asimétricas coherentes con una variable de precio.
"""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
from statsmodels.tsa.arima.model import ARIMA
from statsmodels.tsa.stattools import adfuller

from src.logger import get_logger
from src.models.base import BaseForecastModel

logger = get_logger(__name__)

_MAX_P = 2
_MAX_Q = 2


class SarimaModel(BaseForecastModel):
    """ARIMA con selección de órdenes por AIC e intervalos analíticos.

    Para series de precios de materias primas a escala mensual, el modelo más
    común es alguna variante de ARIMA(p,1,q) sobre el logaritmo, dado que las
    series tienen raíz unitaria y varianza dependiente del nivel. El grid
    search sobre p y q identifica la estructura de autocorrelación restante
    después de diferenciar.
    """

    def __init__(self, max_p: int = _MAX_P, max_q: int = _MAX_Q, use_log: bool = True) -> None:
        self.max_p = max_p
        self.max_q = max_q
        self.use_log = use_log
        self._result = None
        self._order: tuple[int, int, int] | None = None
        self._log_applied: bool = False

    def fit(self, series: pd.Series) -> "SarimaModel":
        """Ajusta el mejor ARIMA sobre la serie de entrenamiento.

        Aplica logaritmo cuando la serie es estrictamente positiva, determina
        el grado de integración con ADF y luego busca los órdenes AR y MA que
        minimizan el AIC. Si ninguna combinación converge usa ARIMA(1,d,0) como
        respaldo.

        Args:
            series: Serie mensual de precios sin NaN.

        Returns:
            La misma instancia, para permitir encadenamiento.
        """
        series = series.dropna()

        self._log_applied = bool(self.use_log and (series > 0).all())
        work = np.log(series) if self._log_applied else series

        d = _integration_order(work)

        best_aic = np.inf
        best_result = None
        best_order = (1, d, 0)

        with warnings.catch_warnings():
            warnings.filterwarnings("ignore")
            for p in range(self.max_p + 1):
                for q in range(self.max_q + 1):
                    if p == 0 and q == 0:
                        continue
                    try:
                        mdl = ARIMA(work, order=(p, d, q))
                        res = mdl.fit(method_kwargs={"maxiter": 300, "disp": False})
                        if res.aic < best_aic:
                            best_aic = res.aic
                            best_order = (p, d, q)
                            best_result = res
                    except Exception:
                        pass

        if best_result is None:
            with warnings.catch_warnings():
                warnings.filterwarnings("ignore")
                best_result = ARIMA(work, order=best_order).fit()

        self._result = best_result
        self._order = best_order
        logger.info(
            "ARIMA(%d,%d,%d) seleccionado para '%s'  log=%s  AIC=%.2f",
            *best_order,
            series.name or "serie",
            self._log_applied,
            best_result.aic,
        )
        return self

    def predict(self, horizon: int, confidence_level: float) -> pd.DataFrame:
        """Proyecta el horizonte pedido con intervalos analíticos.

        Args:
            horizon: Número de pasos (meses) a proyectar.
            confidence_level: Nivel de confianza, p.ej. 0.90 para IC del 90%.

        Returns:
            DataFrame con columnas mean, lower y upper indexado por fecha.
        """
        if self._result is None:
            raise RuntimeError("Llame a fit() antes de predict().")

        alpha = 1 - confidence_level
        fc = self._result.get_forecast(steps=horizon)
        frame = fc.summary_frame(alpha=alpha)

        mean = frame["mean"].values
        lower = frame["mean_ci_lower"].values
        upper = frame["mean_ci_upper"].values

        if self._log_applied:
            # Reexpresar a la escala original. La exponencial preserva el orden,
            # así que las cotas siguen siendo válidas y resultan asimétricas.
            mean, lower, upper = np.exp(mean), np.exp(lower), np.exp(upper)

        return pd.DataFrame(
            {"mean": mean, "lower": lower, "upper": upper},
            index=frame.index,
        )


def _integration_order(series: pd.Series, max_d: int = 2) -> int:
    """Determina el grado de integración necesario con pruebas ADF sucesivas."""
    current = series.copy()
    for d in range(max_d):
        pval = adfuller(current.dropna(), autolag="AIC")[1]
        if pval <= 0.05:
            return d
        current = current.diff()
    return max_d
