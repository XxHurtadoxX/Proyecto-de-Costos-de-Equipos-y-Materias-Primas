"""Modelo de machine learning basado en XGBoost sobre rezagos.

XGBoost es la otra implementación de referencia de boosting por gradiente.
Comparte con LightGBM toda la mecánica de rezagos e intervalos y solo cambia
el motor, lo que permite contrastar dos bibliotecas maduras bajo el mismo
protocolo de evaluación.
"""
from __future__ import annotations

from src.models.ml_forecast import LagBoostingModel


class XGBoostModel(LagBoostingModel):
    """Boosting de XGBoost sobre características técnicas, directo multi-horizonte."""

    def __init__(self, max_horizon: int = 3, random_state: int = 77, **params) -> None:
        super().__init__(
            backend="xgboost",
            max_horizon=max_horizon,
            random_state=random_state,
            **params,
        )
