"""Ingesta de los archivos crudos de materias primas y equipos.

Cada archivo viene en un formato distinto. X usa comas con fechas en orden
descendente, Y usa punto y coma como separador, fechas en formato dia/mes/año
y coma como decimal, Z trae las columnas en orden invertido. Esta capa solo
lee y estandariza la estructura; no aplica reglas de negocio.
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd

from src.logger import get_logger

logger = get_logger(__name__)


def read_series(path: str | Path, name: str) -> pd.DataFrame:
    """Lee un archivo de precios crudos y devuelve un DataFrame con columna Date y name.

    Detecta automáticamente el separador de campo y el separador decimal.
    Para archivos con separador punto y coma asume fechas en formato europeo
    (dia/mes/año). Las columnas en orden invertido (como en Z.csv) se
    reordenan por nombre.

    Args:
        path: Ruta al archivo CSV crudo.
        name: Nombre que se asigna a la columna de precios en la salida.

    Returns:
        DataFrame con índice DatetimeIndex ordenado ascendentemente y una
        sola columna de precio llamada name.
    """
    path = Path(path)

    with open(path, "r", encoding="utf-8") as fh:
        header_line = fh.readline()

    sep = ";" if ";" in header_line else ","
    # Los archivos con separador de campo punto y coma usan coma como decimal
    decimal_sep = "," if sep == ";" else "."

    logger.info("Leyendo %s  sep=%r  decimal=%r", path.name, sep, decimal_sep)

    # Leer todo como texto para manejar con precision los formatos mixtos
    raw = pd.read_csv(path, sep=sep, dtype=str)
    raw.columns = [c.strip().lower() for c in raw.columns]

    col_list = list(raw.columns)
    date_col = next((c for c in col_list if c == "date"), None)
    price_col = next((c for c in col_list if c == "price"), None)

    if date_col is None or price_col is None:
        raise ValueError(
            f"No se encontraron columnas 'date' y 'price' en {path.name}. "
            f"Columnas detectadas: {col_list}"
        )

    # Normalizar el precio: quitar espacios y convertir decimal europeo
    prices = (
        raw[price_col]
        .str.strip()
        .str.replace(",", ".", regex=False)
    )
    prices = pd.to_numeric(prices, errors="coerce")

    # Las fechas en Y.csv vienen en formato dia/mes/año
    dayfirst = sep == ";"
    dates = pd.to_datetime(raw[date_col].str.strip(), dayfirst=dayfirst)

    out = pd.DataFrame({name: prices.values}, index=dates)
    out.index.name = "Date"
    out = out.sort_index()
    out = out[~out.index.duplicated(keep="first")]
    out = out.dropna()

    logger.info(
        "%s: %d observaciones  %s -> %s",
        name,
        len(out),
        out.index.min().date(),
        out.index.max().date(),
    )
    return out


def read_consolidated(path: str | Path) -> pd.DataFrame:
    """Lee el histórico ya alineado de materias primas y equipos.

    Args:
        path: Ruta al CSV consolidado.

    Returns:
        DataFrame con índice DatetimeIndex y columnas Price_X, Price_Y,
        Price_Z, Price_Equipo1, Price_Equipo2.
    """
    path = Path(path)
    df = pd.read_csv(path, parse_dates=["Date"], index_col="Date")
    df = df.sort_index()
    logger.info(
        "Histórico consolidado: %d filas  %s -> %s",
        len(df),
        df.index.min().date(),
        df.index.max().date(),
    )
    return df
