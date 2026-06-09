"""Pruebas de la estimación de la relación estructural.

Verifica que las funciones estadísticas recuperen pesos conocidos de un
conjunto de datos sintético, y que las métricas de diagnóstico (ADF, VIF,
cointegración) se comporten correctamente en casos controlados.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.models.relationship import (
    adf_test,
    cointegration_test,
    difference_regression,
    estimate_weights,
    ols_diagnostics,
    variance_inflation,
)

RNG = np.random.default_rng(42)
N = 800


def _synthetic_df() -> pd.DataFrame:
    """Genera datos sintéticos con pesos conocidos para pruebas.

    Se usan valores independientes sin autocorrelación para que Z no tenga
    correlación espuria con Equipo1 y el test de significancia sea limpio.
    """
    idx = pd.date_range("2010-01-01", periods=N, freq="D")
    # Variables i.i.d. en rangos realistas: sin autocorrelación entre ellas
    X = RNG.uniform(50.0, 110.0, N)
    Y = RNG.uniform(400.0, 650.0, N)
    Z = RNG.uniform(1500.0, 2800.0, N)

    # Pesos conocidos: Equipo1 = 0.2·X + 0.8·Y + ruido pequeño
    eq1 = 0.2 * X + 0.8 * Y + RNG.normal(0, 0.3, N)
    # Equipo2 = (X + Y + Z) / 3 + ruido pequeño
    eq2 = (X + Y + Z) / 3.0 + RNG.normal(0, 0.3, N)

    return pd.DataFrame(
        {"Price_X": X, "Price_Y": Y, "Price_Z": Z,
         "Price_Equipo1": eq1, "Price_Equipo2": eq2},
        index=idx,
    )


DF = _synthetic_df()


# --- estimate_weights -------------------------------------------------------

def test_pesos_reproducen_equipos():
    """OLS recupera los pesos conocidos dentro de una tolerancia razonable."""
    res = estimate_weights(DF, "Price_Equipo1", ["Price_X", "Price_Y", "Price_Z"])

    assert abs(res["coef"]["Price_X"] - 0.2) < 0.05, (
        f"Coeficiente X esperado ~0.20, obtenido {res['coef']['Price_X']:.4f}"
    )
    assert abs(res["coef"]["Price_Y"] - 0.8) < 0.05, (
        f"Coeficiente Y esperado ~0.80, obtenido {res['coef']['Price_Y']:.4f}"
    )
    assert res["r2"] > 0.99, f"R2 esperado > 0.99, obtenido {res['r2']:.4f}"
    assert "Price_Z" not in res["significant_regressors"], (
        "Z no debería ser significativa para el Equipo1"
    )


def test_pesos_equipo2():
    """OLS recupera los tres pesos iguales del Equipo2."""
    res = estimate_weights(DF, "Price_Equipo2", ["Price_X", "Price_Y", "Price_Z"])

    for col in ["Price_X", "Price_Y", "Price_Z"]:
        coef = res["coef"][col]
        assert abs(coef - 1 / 3) < 0.05, (
            f"Coeficiente {col} esperado ~0.333, obtenido {coef:.4f}"
        )
    assert res["r2"] > 0.99
    assert set(res["significant_regressors"]) == {"Price_X", "Price_Y", "Price_Z"}


def test_estimate_weights_r2_coherente():
    """R2 y R2_adj deben ser positivos y menores o iguales a 1."""
    res = estimate_weights(DF, "Price_Equipo1", ["Price_X", "Price_Y", "Price_Z"])
    assert 0 < res["r2"] <= 1
    assert 0 < res["r2_adj"] <= res["r2"]


# --- ols_diagnostics y difference_regression --------------------------------

def test_ols_diagnostics_hac_confirma_jerarquia():
    """Los diagnósticos devuelven HAC y mantienen a Z fuera del Equipo1."""
    res = ols_diagnostics(DF, "Price_Equipo1", ["Price_X", "Price_Y", "Price_Z"])
    for key in ("durbin_watson", "breusch_godfrey_pvalue", "breusch_pagan_pvalue",
                "jarque_bera_pvalue", "hac_pvalues", "significant_regressors_hac"):
        assert key in res, f"Campo '{key}' ausente en ols_diagnostics"
    assert "Price_Z" not in res["significant_regressors_hac"], (
        "Z no debería ser significativa para el Equipo1 ni con errores robustos"
    )
    assert {"Price_X", "Price_Y"}.issubset(set(res["significant_regressors_hac"]))


def test_difference_regression_recupera_corto_plazo():
    """La regresión en diferencias recupera el peso de Y y descarta Z."""
    res = difference_regression(DF, "Price_Equipo1", ["Price_X", "Price_Y", "Price_Z"])
    assert abs(res["coef"]["Price_Y"] - 0.8) < 0.1, (
        f"Peso de Y en corto plazo esperado ~0.80, obtenido {res['coef']['Price_Y']:.4f}"
    )
    assert "Price_Z" not in res["significant_regressors"], (
        "Z no debería ser significativa en el corto plazo del Equipo1"
    )


# --- adf_test ---------------------------------------------------------------

def test_adf_serie_estacionaria():
    """Ruido blanco puro es estacionario; ADF debe detectarlo."""
    white_noise = pd.Series(RNG.normal(0, 1, 500))
    res = adf_test(white_noise)
    assert res["is_stationary"], (
        f"Ruido blanco debería ser estacionario, p={res['p_value']:.4f}"
    )


def test_adf_caminata_aleatoria_no_estacionaria():
    """Una caminata aleatoria no es estacionaria."""
    walk = pd.Series(RNG.normal(0, 1, 500).cumsum())
    res = adf_test(walk)
    assert not res["is_stationary"], (
        f"Caminata aleatoria no debería ser estacionaria, p={res['p_value']:.4f}"
    )


def test_adf_devuelve_campos_esperados():
    series = pd.Series(RNG.normal(0, 1, 200))
    res = adf_test(series)
    for key in ("statistic", "p_value", "n_lags", "critical_values", "is_stationary"):
        assert key in res, f"Campo '{key}' ausente en el resultado de adf_test"


# --- variance_inflation -----------------------------------------------------

def test_vif_sin_multicolinealidad():
    """Variables independientes tienen VIF cercano a 1."""
    idx = pd.date_range("2020-01-01", periods=200, freq="D")
    df = pd.DataFrame({
        "A": RNG.normal(0, 1, 200),
        "B": RNG.normal(0, 1, 200),
        "C": RNG.normal(0, 1, 200),
    }, index=idx)
    vif = variance_inflation(df, ["A", "B", "C"])
    assert (vif < 5).all(), f"VIF esperado bajo para variables independientes: {vif.to_dict()}"


def test_vif_con_multicolinealidad():
    """Variables casi perfectamente correlacionadas tienen VIF muy alto."""
    idx = pd.date_range("2020-01-01", periods=200, freq="D")
    base = RNG.normal(0, 1, 200)
    df = pd.DataFrame({
        "A": base,
        "B": base + RNG.normal(0, 0.01, 200),  # casi idéntica a A
    }, index=idx)
    vif = variance_inflation(df, ["A", "B"])
    assert vif.max() > 100, "VIF esperado muy alto para variables casi colineales"


# --- cointegration_test -----------------------------------------------------

def test_cointegracion_relacion_deterministica():
    """Dos series ligadas por una relación lineal exacta deben cointegrar."""
    idx = pd.date_range("2020-01-01", periods=300, freq="D")
    X = pd.Series(RNG.normal(0, 1, 300).cumsum(), index=idx, name="X")
    Y = pd.Series(2.5 * X.values + RNG.normal(0, 0.1, 300), index=idx, name="Y")

    res = cointegration_test(Y, X.to_frame())
    assert res["cointegrated"], (
        f"Series ligadas linealmente deberían cointegrar, p={res['residuals_adf_pvalue']:.4f}"
    )


def test_cointegracion_sin_relacion():
    """Dos caminatas aleatorias independientes no deberían cointegrar."""
    idx = pd.date_range("2020-01-01", periods=500, freq="D")
    X = pd.Series(RNG.normal(0, 1, 500).cumsum(), index=idx, name="X")
    Y = pd.Series(RNG.normal(0, 1, 500).cumsum(), index=idx, name="Y")

    res = cointegration_test(Y, X.to_frame())
    # Este test es probabilístico: con N=500 y series sin relación,
    # se espera que no cointegren la mayoría de las veces.
    # Se acepta p > 0.01 como evidencia razonable de no cointegración.
    assert res["residuals_adf_pvalue"] > 0.01 or not res["cointegrated"], (
        "Caminatas independientes no deberían cointegrar de forma consistente"
    )
