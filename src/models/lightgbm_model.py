"""Modelo de machine learning basado en LightGBM sobre rezagos.

LightGBM representa a la familia de árboles potenciados por gradiente dentro
de la comparación de modelos. La lógica de rezagos, pronóstico recursivo e
intervalos vive en LagBoostingModel; aquí solo se fija el motor concreto para
que la fábrica pueda instanciarlo por nombre de estrategia.
"""
from __future__ import annotations

from src.models.ml_forecast import LagBoostingModel


class LightGBMModel(LagBoostingModel):
    """Boosting de LightGBM sobre características técnicas, directo multi-horizonte."""

    def __init__(self, max_horizon: int = 3, random_state: int = 77, **params) -> None:
        super().__init__(
            backend="lightgbm",
            max_horizon=max_horizon,
            random_state=random_state,
            **params,
        )
