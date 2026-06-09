"""Pruebas de las herramientas del agente y del control anti-evasión.

Cubren la lógica determinista del simulador de escenarios (parseo del horizonte
temporal y del shock, y recálculo encadenando las proyecciones con los pesos
OLS) y la detección de respuestas evasivas del agente, que son las piezas que
evitan alucinaciones en la conversación.

El simulador se instancia con endpoint_url="" para forzar el cálculo local y
no depender de la red durante las pruebas.
"""
from __future__ import annotations

import json

import pytest

from src.agent.agent import Agent
from src.agent.tools.scenario_tool import ScenarioTool


@pytest.fixture
def models_dir(tmp_path):
    """Crea artefactos mínimos de pesos y pronóstico para las pruebas."""
    weights = {
        "equipo1": {
            "coef": {"Price_X": 0.2, "Price_Y": 0.8, "Price_Z": 0.0},
            "intercept": 0.0,
        },
        "equipo2": {
            "coef": {"Price_X": 1 / 3, "Price_Y": 1 / 3, "Price_Z": 1 / 3},
            "intercept": 0.0,
        },
    }
    dates = ["2023-09-01", "2023-10-01", "2023-11-01"]
    forecast = {
        "Price_X": {"dates": dates, "mean": [100.0, 101.0, 102.0],
                    "lower": [90.0, 88.0, 86.0], "upper": [110.0, 114.0, 118.0]},
        "Price_Y": {"dates": dates, "mean": [500.0, 505.0, 510.0],
                    "lower": [470.0, 460.0, 450.0], "upper": [530.0, 550.0, 570.0]},
        "Price_Z": {"dates": dates, "mean": [2000.0, 2010.0, 2020.0],
                    "lower": [1900.0, 1850.0, 1800.0], "upper": [2100.0, 2170.0, 2240.0]},
        "equipo1": {"dates": dates, "mean": [420.0, 424.0, 428.0],
                    "lower": [400.0, 402.0, 404.0], "upper": [440.0, 446.0, 452.0]},
        "equipo2": {"dates": dates, "mean": [866.67, 872.0, 877.33],
                    "lower": [820.0, 818.0, 816.0], "upper": [913.0, 926.0, 939.0]},
    }
    (tmp_path / "relationship_weights.json").write_text(json.dumps(weights), encoding="utf-8")
    (tmp_path / "forecast_summary.json").write_text(json.dumps(forecast), encoding="utf-8")
    return tmp_path


def _tool(models_dir):
    """Instancia el simulador en modo local (sin endpoint)."""
    return ScenarioTool(models_dir, endpoint_url="")


def test_scenario_parsea_y_sube(models_dir):
    """Un alza de 10% en Y (mes 1 por defecto) sube el costo del Equipo 1 ~9.5%."""
    out = _tool(models_dir).run("Y +10%")
    # Base Equipo1 mes 1 = 420 ; shock Y 500 -> 550 ; delta = 0.8*50 = 40 ; nuevo = 460
    assert "Equipo 1" in out
    assert "460.00" in out
    assert "+9.5%" in out  # (460-420)/420 = 9.52%


def test_scenario_infiere_baja_por_palabra(models_dir):
    """Sin signo explícito, 'baja' debe interpretarse como caída."""
    out = _tool(models_dir).run("X baja 5%")
    # X 100 -> 95 ; delta Equipo1 = 0.2*(-5) = -1 ; 420 -> 419
    assert "419.00" in out
    assert "-1.00" in out  # delta negativo


def test_scenario_sin_shock_devuelve_pronostico(models_dir):
    """Una consulta sin porcentaje devuelve el costo proyectado del horizonte."""
    out = _tool(models_dir).run("¿cuál será el costo del equipo 1?")
    assert "Costo proyectado" in out
    assert "420.00" in out  # media del Equipo 1 en el mes 1


def test_scenario_horizonte_en_meses(models_dir):
    """'a 2 meses' usa la proyección del segundo mes."""
    out = _tool(models_dir).run("costo del equipo 1 a 2 meses")
    assert "mes 2" in out
    assert "424.00" in out  # media del Equipo 1 en el mes 2


def test_scenario_horizonte_en_dias(models_dir):
    """'en 90 días' se traduce a 3 meses."""
    out = _tool(models_dir).run("costo del equipo 1 en 90 días")
    assert "mes 3" in out
    assert "428.00" in out  # media del Equipo 1 en el mes 3


def test_scenario_shock_con_horizonte(models_dir):
    """Shock de X en el próximo mes desplaza el costo del Equipo 1 en +10."""
    out = _tool(models_dir).run("X sube 50% el próximo mes")
    # X 100 -> 150 ; delta Equipo1 = 0.2*50 = 10 ; 420 -> 430
    assert "430.00" in out


def test_scenario_z_no_afecta_equipo1(models_dir):
    """Z tiene peso 0 en Equipo 1: su shock no cambia ese costo."""
    out = _tool(models_dir).run("Z sube 20%")
    assert "Equipo 1: 420.00 -> 420.00" in out


def test_hedging_detecta_evasion():
    """El agente reconoce frases evasivas para forzar el uso de herramientas."""
    assert Agent._is_hedging("Lamento no poder proporcionar información actualizada.")
    assert Agent._is_hedging("Sin ese contexto, es difícil evaluar.")
    assert not Agent._is_hedging("El costo esperado es 459.73 con intervalo [421, 498].")
