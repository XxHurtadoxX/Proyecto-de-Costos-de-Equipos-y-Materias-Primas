"""Limpieza y alineación temporal de las series de precios.

La imputación por relleno hacia adelante es la opción natural para precios
de mercado: cuando el mercado cierra (fin de semana, festivo), el precio
vigente es simplemente el último conocido. El relleno con media global se
descarta porque aplana la varianza de la serie y distorsiona la relación
entre variables.
"""
from __future__ import annotations

import pandas as pd

from src.logger import get_logger

logger = get_logger(__name__)

# Máximo de días consecutivos a rellenar hacia adelante.
# Siete días cubre una semana natural completa (fin de semana + un festivo).
_FFILL_LIMIT = 7
_BFILL_LIMIT = 3


def align_calendar(
    frames: list[pd.DataFrame],
    freq: str = "D",
) -> pd.DataFrame:
    """Une varias series en un calendario común por fecha.

    Hace una unión externa sobre los índices para conservar todas las fechas
    donde alguna serie tiene dato. Luego recorta al rango de solapamiento
    entre todas las series, de modo que el intervalo final es coherente para
    todos los predictores.

    Args:
        frames: Lista de DataFrames con DatetimeIndex, uno por serie.
        freq: Frecuencia del calendario de reindexado final. Por defecto "D"
            (días calendario). Use "B" para días hábiles.

    Returns:
        DataFrame con todas las series unidas y el índice recortado al rango
        de solapamiento.
    """
    if not frames:
        raise ValueError("La lista de series está vacía.")

    # Unión externa para no perder ninguna fecha observada
    merged = frames[0]
    for frame in frames[1:]:
        merged = merged.join(frame, how="outer")

    merged = merged.sort_index()

    # El inicio es el más tardío (todas las series ya tienen datos a partir de ahí).
    # El fin es el más tardío también: si una serie termina antes que las demás,
    # los huecos se cubren con ffill en handle_missing.
    start = max(f.index.min() for f in frames)
    end = max(f.index.max() for f in frames)

    # Hueco absoluto: el inicio más tardío supera el fin más temprano -> no hay
    # ningún rango donde todas las series tengan datos simultáneamente.
    earliest_end = min(f.index.max() for f in frames)
    if start > earliest_end:
        raise ValueError(
            f"Las series tienen un hueco sin solapamiento real. "
            f"Inicio más tardío: {start.date()}, fin más temprano: {earliest_end.date()}."
        )

    logger.info("Rango activo: %s -> %s", start.date(), end.date())

    merged = merged.loc[start:end]

    # Reindexar al calendario deseado para que queden explícitas las fechas sin dato
    full_index = pd.date_range(start=start, end=end, freq=freq)
    merged = merged.reindex(full_index)
    merged.index.name = "Date"

    nulos = merged.isnull().sum().sum()
    logger.info("Celdas a imputar tras reindexado: %d", nulos)

    return merged


def handle_missing(df: pd.DataFrame) -> pd.DataFrame:
    """Imputa faltantes con relleno hacia adelante y registra el resultado.

    El relleno hacia adelante se limita a _FFILL_LIMIT días para evitar
    propagar precios obsoletos demasiado lejos en el tiempo. Si aún quedan
    nulos al inicio de la serie (porque no hay observación previa), se aplica
    relleno hacia atrás con un límite conservador.

    Args:
        df: DataFrame con DatetimeIndex. Puede contener NaN.

    Returns:
        DataFrame con los faltantes imputados.
    """
    null_before = df.isnull().sum()
    total_before = null_before.sum()

    if total_before > 0:
        detalle = null_before[null_before > 0].to_dict()
        logger.info("Nulos antes de imputar: %s", detalle)

    df = df.ffill(limit=_FFILL_LIMIT)
    df = df.bfill(limit=_BFILL_LIMIT)

    total_after = df.isnull().sum().sum()
    logger.info(
        "Nulos imputados: %d  ->  restantes: %d",
        total_before - total_after,
        total_after,
    )

    return df
