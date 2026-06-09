"""Pruebas de limpieza, alineación e imputación de datos."""
import pandas as pd
import pytest

from src.data.clean import align_calendar, handle_missing
from src.data.validation import validate_prices


def _make_series(name: str, start: str, periods: int, values=None) -> pd.DataFrame:
    idx = pd.date_range(start, periods=periods, freq="D")
    vals = values if values is not None else list(range(1, periods + 1))
    return pd.DataFrame({name: vals}, index=idx)


# --- validate_prices -------------------------------------------------------

def test_validate_prices_rechaza_negativos():
    df = pd.DataFrame(
        {"Price_X": [1.0, -2.0]},
        index=pd.to_datetime(["2020-01-01", "2020-01-02"]),
    )
    with pytest.raises(AssertionError):
        validate_prices(df, ["Price_X"])


def test_validate_prices_rechaza_nulos():
    df = pd.DataFrame(
        {"Price_X": [1.0, None]},
        index=pd.to_datetime(["2020-01-01", "2020-01-02"]),
    )
    with pytest.raises(AssertionError):
        validate_prices(df, ["Price_X"])


def test_validate_prices_rechaza_duplicados():
    df = pd.DataFrame(
        {"Price_X": [1.0, 2.0]},
        index=pd.to_datetime(["2020-01-01", "2020-01-01"]),
    )
    with pytest.raises(AssertionError):
        validate_prices(df, ["Price_X"])


def test_validate_prices_supera_con_datos_correctos():
    df = pd.DataFrame(
        {"Price_X": [1.0, 2.0, 3.0]},
        index=pd.date_range("2020-01-01", periods=3, freq="D"),
    )
    validate_prices(df, ["Price_X"])  # no debe lanzar excepción


# --- align_calendar --------------------------------------------------------

def test_align_calendar_rango_solapamiento():
    """El índice resultante comienza y termina en el solapamiento exacto."""
    f1 = _make_series("A", "2020-01-01", 5)   # 2020-01-01 a 2020-01-05
    f2 = _make_series("B", "2020-01-03", 5)   # 2020-01-03 a 2020-01-07

    result = align_calendar([f1, f2])

    assert result.index.min() == pd.Timestamp("2020-01-03")
    assert result.index.max() == pd.Timestamp("2020-01-07")


def test_align_calendar_une_columnas():
    """Las columnas de todas las series aparecen en el resultado."""
    f1 = _make_series("X", "2020-01-01", 4)
    f2 = _make_series("Y", "2020-01-01", 4)
    f3 = _make_series("Z", "2020-01-01", 4)

    result = align_calendar([f1, f2, f3])

    assert set(result.columns) == {"X", "Y", "Z"}


def test_align_calendar_sin_solapamiento_lanza_error():
    f1 = _make_series("A", "2020-01-01", 3)   # termina 2020-01-03
    f2 = _make_series("B", "2020-02-01", 3)   # empieza 2020-02-01

    with pytest.raises(ValueError):
        align_calendar([f1, f2])


# --- handle_missing --------------------------------------------------------

def test_handle_missing_ffill_rellena_gaps():
    """handle_missing propaga el último valor conocido hacia adelante."""
    idx = pd.date_range("2020-01-01", periods=5, freq="D")
    df = pd.DataFrame({"Price_X": [10.0, None, None, 40.0, 50.0]}, index=idx)

    result = handle_missing(df)

    assert result["Price_X"].iloc[1] == 10.0
    assert result["Price_X"].iloc[2] == 10.0


def test_handle_missing_bfill_rellena_inicio():
    """handle_missing usa bfill para nulos al inicio de la serie."""
    idx = pd.date_range("2020-01-01", periods=4, freq="D")
    df = pd.DataFrame({"Price_X": [None, None, 30.0, 40.0]}, index=idx)

    result = handle_missing(df)

    assert result["Price_X"].iloc[0] == 30.0
    assert result["Price_X"].iloc[1] == 30.0
