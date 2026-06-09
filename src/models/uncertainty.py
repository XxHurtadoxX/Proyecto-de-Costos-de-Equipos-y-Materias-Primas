"""Utilidades para cuantificar la incertidumbre de las predicciones.

El caso exige rangos o intervalos, no solo un valor puntual. Este modulo
reune helpers para intervalos por cuantiles y, opcionalmente, prediccion
conforme cuando se quiera una cobertura con garantia teorica.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def empirical_interval(samples: np.ndarray, confidence_level: float) -> tuple[float, float]:
    """Devuelve los limites del intervalo a partir de muestras simuladas."""
    alpha = 1 - confidence_level
    lower = np.quantile(samples, alpha / 2, axis=0)
    upper = np.quantile(samples, 1 - alpha / 2, axis=0)
    return lower, upper
