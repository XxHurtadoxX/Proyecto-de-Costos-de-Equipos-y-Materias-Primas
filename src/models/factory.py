"""Fabrica de modelos. Traduce el nombre de estrategia en una instancia.

Agregar un modelo nuevo solo exige registrarlo en el diccionario, sin tocar
el codigo que lo consume. Los modelos univariados se crean con build_model;
el VAR es multivariado y necesita el marco completo, por lo que se construye
con build_material_model, que conoce la materia prima objetivo.
"""
from __future__ import annotations

import pandas as pd

from src.models.base import BaseForecastModel
from src.models.ets_model import EtsModel
from src.models.lightgbm_model import LightGBMModel
from src.models.mv_ml_model import MultivariateBoostingModel
from src.models.sarima_model import SarimaModel
from src.models.var_model import VarModel
from src.models.vecm_model import VecmModel
from src.models.xgboost_model import XGBoostModel

_REGISTRY: dict[str, type[BaseForecastModel]] = {
    "sarima": SarimaModel,
    "ets": EtsModel,
    "lightgbm": LightGBMModel,
    "xgboost": XGBoostModel,
    "var": VarModel,
    "vecm": VecmModel,
    "lightgbm_mv": MultivariateBoostingModel,
}

# Estrategias multivariadas: necesitan el marco completo y la columna objetivo.
_MULTIVARIATE = {"var", "vecm", "lightgbm_mv"}


def build_model(strategy: str, **params) -> BaseForecastModel:
    """Crea el modelo indicado por la configuracion.

    Raises:
        ValueError: Si la estrategia no esta registrada.
    """
    try:
        model_cls = _REGISTRY[strategy]
    except KeyError as exc:
        disponibles = ", ".join(_REGISTRY)
        raise ValueError(f"Estrategia '{strategy}' no existe. Use una de {disponibles}") from exc
    return model_cls(**params)


def build_material_model(
    strategy: str,
    target: str,
    frame: pd.DataFrame,
    **params,
) -> BaseForecastModel:
    """Crea el modelo de una materia prima, inyectando el contexto multivariado.

    Para el VAR se pasa el marco completo y la columna objetivo. Para los
    modelos univariados se delega en build_model y se ignora el marco.

    Args:
        strategy: Nombre de la estrategia.
        target: Columna que se va a pronosticar.
        frame: Marco con todas las series del sistema multivariado.
        params: Parámetros adicionales del modelo.
    """
    if strategy in _MULTIVARIATE:
        model_cls = _REGISTRY[strategy]
        return model_cls(target=target, frame=frame, **params)
    return build_model(strategy, **params)
