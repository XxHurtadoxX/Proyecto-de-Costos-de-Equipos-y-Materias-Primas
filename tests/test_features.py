"""Pruebas de la ingeniería de rezagos respetando el horizonte."""
import pandas as pd
import pytest

from src.features.build_features import make_lags, to_monthly


def _monthly_series(periods: int = 24) -> pd.DataFrame:
    idx = pd.date_range("2020-01-01", periods=periods, freq="MS")
    return pd.DataFrame({"X": range(periods), "Y": range(100, 100 + periods)}, index=idx)


# --- make_lags -------------------------------------------------------------

def test_lags_no_filtran_futuro():
    """El rezago mínimo generado es igual al horizonte; nunca menor."""
    df = _monthly_series(18)
    horizon = 3
    result = make_lags(df, ["X"], horizon)

    lag_col = f"X_lag{horizon}"
    assert lag_col in result.columns

    # Las primeras `horizon` filas deben ser NaN porque no hay historia
    for i in range(horizon):
        assert pd.isna(result[lag_col].iloc[i]), f"Fila {i} debería ser NaN"

    # En la fila `horizon` el rezago debe igualar el valor de X en t=0
    assert result[lag_col].iloc[horizon] == df["X"].iloc[0]


def test_lags_no_generan_columnas_por_debajo_del_horizonte():
    """No se crea ningún lag con índice menor al horizonte."""
    df = _monthly_series(12)
    horizon = 4
    result = make_lags(df, ["X"], horizon)

    lag_cols = [c for c in result.columns if c.startswith("X_lag")]
    lag_indices = [int(c.replace("X_lag", "")) for c in lag_cols]

    assert all(lag >= horizon for lag in lag_indices), (
        f"Se encontraron rezagos por debajo del horizonte {horizon}: "
        f"{[l for l in lag_indices if l < horizon]}"
    )


def test_lags_horizonte_invalido_lanza_error():
    df = _monthly_series(6)
    with pytest.raises(ValueError):
        make_lags(df, ["X"], horizon=0)


def test_lags_columna_inexistente_no_rompe():
    """Si una columna no existe, se omite sin lanzar excepción."""
    df = _monthly_series(12)
    result = make_lags(df, ["X", "NO_EXISTE"], horizon=2)
    # Solo deben aparecer lags de X
    lag_cols = [c for c in result.columns if "NO_EXISTE" in c]
    assert len(lag_cols) == 0


# --- to_monthly ------------------------------------------------------------

def test_to_monthly_produce_un_mes_por_fila():
    """to_monthly devuelve exactamente una fila por mes calendario."""
    idx = pd.date_range("2020-01-01", "2020-06-30", freq="D")
    df = pd.DataFrame({"X": 1.0}, index=idx)

    monthly = to_monthly(df)

    assert len(monthly) == 6


def test_to_monthly_promedia_correctamente():
    """El valor mensual es el promedio de los días del mes."""
    idx = pd.date_range("2020-01-01", periods=3, freq="D")
    df = pd.DataFrame({"X": [10.0, 20.0, 30.0]}, index=idx)

    monthly = to_monthly(df)

    assert abs(monthly["X"].iloc[0] - 20.0) < 1e-9
