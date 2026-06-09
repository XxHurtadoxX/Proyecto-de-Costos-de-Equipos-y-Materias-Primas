"""Validación de calidad de datos antes de entrenar.

Las aserciones aquí actúan como un contrato formal entre la capa de limpieza
y los módulos que construyen modelos. Un precio negativo o un índice temporal
con duplicados debe detener el flujo de inmediato, no producir resultados
silenciosamente incorrectos.
"""
from __future__ import annotations

import pandas as pd

from src.logger import get_logger

logger = get_logger(__name__)


def validate_prices(df: pd.DataFrame, price_cols: list[str]) -> None:
    """Verifica supuestos mínimos de calidad sobre las series de precios.

    Comprueba que no queden nulos tras la imputación, que los precios sean
    estrictamente positivos, que el índice esté ordenado y sin duplicados, y
    que todas las columnas requeridas estén presentes.

    Args:
        df: DataFrame con DatetimeIndex y columnas de precio.
        price_cols: Nombres de las columnas que deben pasar la validación.

    Raises:
        AssertionError: Si alguna regla de calidad no se cumple.
        KeyError: Si alguna columna requerida no existe en el DataFrame.
    """
    columnas_faltantes = [c for c in price_cols if c not in df.columns]
    if columnas_faltantes:
        raise KeyError(f"Columnas ausentes en el DataFrame: {columnas_faltantes}")

    assert not df[price_cols].isna().any().any(), (
        "Hay nulos en las columnas de precio después de la imputación. "
        f"Detalle: {df[price_cols].isna().sum().to_dict()}"
    )

    assert (df[price_cols] > 0).all().all(), (
        "Hay precios no positivos. "
        f"Mínimos: {df[price_cols].min().to_dict()}"
    )

    assert df.index.is_monotonic_increasing, (
        "El índice temporal no está ordenado de forma ascendente."
    )

    assert not df.index.duplicated().any(), (
        f"El índice temporal tiene {df.index.duplicated().sum()} fechas duplicadas."
    )

    logger.info(
        "Validación superada: %d filas  %d columnas  %s -> %s",
        len(df),
        len(price_cols),
        df.index.min().date(),
        df.index.max().date(),
    )
