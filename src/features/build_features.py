"""Ingeniería de variables con control estricto sobre el horizonte temporal.

El principio que gobierna este módulo es sencillo: si el modelo va a predecir
t+h, los predictores que usa solo pueden contener información disponible en t
o antes. Cualquier rezago con índice menor que h viola esa regla y filtra
información del futuro hacia el entrenamiento.
"""
from __future__ import annotations

import pandas as pd

from src.logger import get_logger

logger = get_logger(__name__)

# Número de rezagos que se generan más allá del mínimo obligatorio.
_EXTRA_LAGS = 5


def to_monthly(df: pd.DataFrame, freq: str = "MS") -> pd.DataFrame:
    """Agrega series diarias a frecuencia mensual por promedio.

    El promedio mensual representa el costo medio de adquisición durante el
    mes, que es la magnitud relevante para la planeación presupuestal de una
    fase de obra.

    Args:
        df: DataFrame con DatetimeIndex diario y columnas numéricas.
        freq: Frecuencia de Pandas para el remuestreo. Por defecto "MS"
            (inicio de mes).

    Returns:
        DataFrame con el mismo número de columnas pero a frecuencia mensual.
    """
    monthly = df.resample(freq).mean()
    monthly.index.name = "Date"
    logger.info(
        "Agregación mensual: %d filas diarias -> %d meses (%s -> %s)",
        len(df),
        len(monthly),
        monthly.index.min().date(),
        monthly.index.max().date(),
    )
    return monthly


def make_lags(
    df: pd.DataFrame,
    cols: list[str],
    horizon: int,
) -> pd.DataFrame:
    """Crea rezagos coherentes con el horizonte de predicción.

    Para cada columna en cols genera rezagos desde t-horizon hasta
    t-(horizon + _EXTRA_LAGS), de modo que el más reciente siempre
    corresponde a información que ya estaba disponible al momento de
    hacer la predicción.

    Args:
        df: DataFrame con índice temporal mensual.
        cols: Columnas a rezagar.
        horizon: Horizonte de predicción en periodos. Define el rezago mínimo
            permitido para no filtrar información futura.

    Returns:
        DataFrame original con las columnas de rezagos añadidas. Las primeras
        `horizon + _EXTRA_LAGS` filas tendrán NaN en esas columnas, lo cual
        es correcto porque no hay historia suficiente.
    """
    if horizon <= 0:
        raise ValueError(f"El horizonte debe ser un entero positivo, recibido: {horizon}")

    result = df.copy()
    for col in cols:
        if col not in df.columns:
            logger.warning("Columna '%s' no encontrada en el DataFrame, se omite.", col)
            continue
        for lag in range(horizon, horizon + _EXTRA_LAGS + 1):
            result[f"{col}_lag{lag}"] = df[col].shift(lag)

    n_lag_cols = len(cols) * (_EXTRA_LAGS + 1)
    logger.info(
        "Rezagos creados: %d columnas  (horizonte mínimo: %d)",
        n_lag_cols,
        horizon,
    )
    return result
