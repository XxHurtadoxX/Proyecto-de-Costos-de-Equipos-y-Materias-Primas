"""Interfaz comun para los modelos de pronostico (patron Strategy).

Definir un contrato unico permite intercambiar un modelo clasico por uno de
machine learning cambiando una sola linea de configuracion, sin que el resto
del pipeline se entere de la implementacion concreta.
"""
from __future__ import annotations

from abc import ABC, abstractmethod

import pandas as pd


class BaseForecastModel(ABC):
    """Contrato que todo modelo de pronostico debe cumplir."""

    @abstractmethod
    def fit(self, series: pd.Series) -> "BaseForecastModel":
        """Ajusta el modelo a una serie de tiempo de entrenamiento."""

    @abstractmethod
    def predict(self, horizon: int, confidence_level: float) -> pd.DataFrame:
        """Proyecta el horizonte pedido con intervalos.

        Returns:
            DataFrame con columnas mean, lower y upper indexado por fecha.
        """
