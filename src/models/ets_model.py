"""Suavizamiento exponencial (familia Holt-Winters) con intervalos analíticos.

El suavizamiento exponencial es el competidor clásico natural de ARIMA para
series de precios. Modela nivel, tendencia y, cuando hay suficiente historia,
estacionalidad anual. A diferencia de la formulación antigua, se usa ETSModel
porque expone intervalos de predicción derivados del modelo de espacio de
estados, lo que mantiene coherencia con el resto del pipeline que siempre
reporta media, cota inferior y cota superior.

La configuración (tendencia amortiguada o no, estacionalidad aditiva o
ausente) se elige por AIC sobre un conjunto reducido de variantes, igual que
se hace con el orden del ARIMA.
"""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
from statsmodels.tsa.exponential_smoothing.ets import ETSModel

from src.logger import get_logger
from src.models.base import BaseForecastModel

logger = get_logger(__name__)

_SEASONAL_PERIODS = 12
_MIN_OBS_FOR_SEASONAL = 2 * _SEASONAL_PERIODS


class EtsModel(BaseForecastModel):
    """Holt-Winters con selección de variante por AIC.

    Para precios de materias primas a escala mensual la estructura más común
    es tendencia local con posible amortiguamiento. La estacionalidad anual
    solo se considera cuando hay al menos dos ciclos completos, de lo contrario
    el componente estacional quedaría sin identificar.
    """

    def __init__(self, seasonal_periods: int = _SEASONAL_PERIODS) -> None:
        self.seasonal_periods = seasonal_periods
        self._result = None
        self._series: pd.Series | None = None
        self._config: dict | None = None

    def fit(self, series: pd.Series) -> "EtsModel":
        """Ajusta la mejor variante de suavizamiento exponencial por AIC.

        Args:
            series: Serie mensual de precios sin NaN.

        Returns:
            La misma instancia, para permitir encadenamiento.
        """
        series = series.dropna().astype(float)
        self._series = series

        # Variantes a evaluar. Nivel y tendencia siempre presentes; el
        # amortiguamiento y la estacionalidad se prueban cuando hay datos.
        candidates: list[dict] = [
            {"trend": "add", "damped_trend": False, "seasonal": None},
            {"trend": "add", "damped_trend": True, "seasonal": None},
        ]
        if len(series) >= _MIN_OBS_FOR_SEASONAL:
            candidates.append(
                {"trend": "add", "damped_trend": True, "seasonal": "add"}
            )

        best_aic = np.inf
        best_result = None
        best_config = candidates[0]

        with warnings.catch_warnings():
            warnings.filterwarnings("ignore")
            for cfg in candidates:
                try:
                    kwargs = {
                        "error": "add",
                        "trend": cfg["trend"],
                        "damped_trend": cfg["damped_trend"],
                        "seasonal": cfg["seasonal"],
                    }
                    if cfg["seasonal"] is not None:
                        kwargs["seasonal_periods"] = self.seasonal_periods
                    res = ETSModel(series, **kwargs).fit(disp=False)
                    if np.isfinite(res.aic) and res.aic < best_aic:
                        best_aic = res.aic
                        best_result = res
                        best_config = cfg
                except Exception:
                    continue

        if best_result is None:
            with warnings.catch_warnings():
                warnings.filterwarnings("ignore")
                best_result = ETSModel(series, error="add", trend="add").fit(disp=False)

        self._result = best_result
        self._config = best_config
        logger.info(
            "ETS seleccionado para '%s'  tendencia=%s amortiguada=%s estacional=%s  AIC=%.2f",
            series.name or "serie",
            best_config["trend"],
            best_config["damped_trend"],
            best_config["seasonal"],
            best_result.aic,
        )
        return self

    def predict(self, horizon: int, confidence_level: float) -> pd.DataFrame:
        """Proyecta el horizonte pedido con intervalos del espacio de estados.

        Args:
            horizon: Número de pasos (meses) a proyectar.
            confidence_level: Nivel de confianza, por ejemplo 0.90 para un IC del 90%.

        Returns:
            DataFrame con columnas mean, lower y upper indexado por fecha.
        """
        if self._result is None or self._series is None:
            raise RuntimeError("Llame a fit() antes de predict().")

        alpha = 1 - confidence_level
        start = len(self._series)
        end = start + horizon - 1

        with warnings.catch_warnings():
            warnings.filterwarnings("ignore")
            pred = self._result.get_prediction(start=start, end=end)
            frame = pred.summary_frame(alpha=alpha)

        mean = frame["mean"].to_numpy()
        lower = frame.get("pi_lower", frame["mean"]).to_numpy()
        upper = frame.get("pi_upper", frame["mean"]).to_numpy()

        index = _future_index(self._series, horizon)
        return pd.DataFrame({"mean": mean, "lower": lower, "upper": upper}, index=index)


def _future_index(series: pd.Series, horizon: int) -> pd.DatetimeIndex:
    """Construye el índice de fechas futuras respetando la frecuencia mensual."""
    freq = series.index.freq or pd.infer_freq(series.index) or "MS"
    last = series.index[-1]
    return pd.date_range(start=last, periods=horizon + 1, freq=freq)[1:]
