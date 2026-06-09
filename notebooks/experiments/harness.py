"""Harness de evaluacion para la busqueda exhaustiva de modelos de pronostico.

Mide cuatro dimensiones, no solo el MAPE, siguiendo la literatura de pronostico
probabilistico (Hyndman & Athanasopoulos; Gneiting & Raftery 2007):

  - MASE (Mean Absolute Scaled Error). Escala el error absoluto por el del
    pronostico ingenuo de un paso (camino aleatorio) en el entrenamiento. MASE<1
    significa que el modelo le gana al camino aleatorio; MASE~1, que no aporta
    nada sobre repetir el ultimo valor. Es la metrica que delata a un modelo que
    colapsa en un paseo aleatorio, por mas bajo que sea su MAPE.
  - Winkler / Interval Score al 90%. Score propio para intervalos: premia
    intervalos angostos pero castiga, con peso 2/alpha, cada vez que el valor
    real cae fuera. Mas bajo es mejor.
  - CRPS (Continuous Ranked Probability Score). Score propio para toda la
    distribucion predictiva, calculado con la forma cerrada gaussiana a partir
    de la media y la desviacion implicita en el intervalo. Mas bajo es mejor.
  - MAPE, RMSE, cobertura y ancho, para continuidad con el resto del proyecto.

Ademas reporta la 'planitud' del pronostico (cambio relativo de la media sobre
el horizonte): un modelo tipo paseo aleatorio la tiene ~0. Sirve para excluir
los pronosticos planos que el negocio no quiere, aunque acierten el punto.

El backtest avanza el origen mes a mes desde min_train hasta el final, de modo
que se promedian del orden de cien evaluaciones por serie. predict_fn recibe el
corte y devuelve media, inferior y superior; cerrar sobre el marco completo deja
que los modelos multivariados recorten al tramo de entrenamiento sin fuga.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np
import pandas as pd
from scipy import stats

_Z90 = float(stats.norm.ppf(0.95))  # z del IC 90%


@dataclass
class FoldResult:
    """Metricas agregadas de un modelo sobre todos los origenes del backtest."""

    mape: float
    mase: float
    crps: float
    winkler: float
    rmse: float
    coverage: float
    rel_width: float
    flatness: float
    n_origins: int

    def as_row(self) -> dict:
        return {
            "MASE": round(self.mase, 4),
            "CRPS": round(self.crps, 3),
            "Winkler": round(self.winkler, 3),
            "MAPE": round(self.mape, 3),
            "Cobertura90": round(self.coverage, 3),
            "AnchoRel": round(self.rel_width, 3),
            "Planitud": round(self.flatness, 4),
            "origenes": self.n_origins,
        }


def _crps_gaussian(y: np.ndarray, mu: np.ndarray, sigma: np.ndarray) -> np.ndarray:
    """CRPS en forma cerrada para una predictiva gaussiana N(mu, sigma)."""
    sigma = np.maximum(sigma, 1e-9)
    z = (y - mu) / sigma
    return sigma * (z * (2 * stats.norm.cdf(z) - 1) + 2 * stats.norm.pdf(z) - 1 / np.sqrt(np.pi))


def _winkler(y: np.ndarray, lo: np.ndarray, hi: np.ndarray, alpha: float) -> np.ndarray:
    """Interval/Winkler score para un IC de nivel 1-alpha."""
    width = hi - lo
    below = y < lo
    above = y > hi
    score = width.copy()
    score[below] += (2.0 / alpha) * (lo[below] - y[below])
    score[above] += (2.0 / alpha) * (y[above] - hi[above])
    return score


def rolling_origin_eval(
    series: pd.Series,
    predict_fn: Callable[[int, int, float], tuple[np.ndarray, np.ndarray, np.ndarray]],
    horizon: int = 3,
    min_train: int = 72,
    step: int = 1,
    confidence_level: float = 0.90,
    max_origin: int | None = None,
) -> FoldResult:
    """Backtest de origen movil que mide precision, calibracion y planitud.

    max_origin acota el ultimo origen evaluado (exclusivo). Sirve para separar de
    forma temporal una ventana de tuning de una de test: tuning con max_origin=K
    usa solo origenes < K; test con min_train=K usa solo origenes >= K. Asi la
    seleccion de hiperparametros nunca ve los errores del periodo de prueba.
    """
    n = len(series)
    end = n if max_origin is None else min(max_origin, n)
    alpha = 1 - confidence_level
    apes, sqerr, scaled, crps, wink, covered, widths, flats = ([] for _ in range(8))
    origins = 0

    for cut in range(min_train, end, step):
        train = series.iloc[:cut]
        test = series.iloc[cut:cut + horizon]
        n_steps = min(horizon, len(test))
        if n_steps < 1:
            break
        y_true = test.values[:n_steps].astype(float)

        try:
            mean, lower, upper = predict_fn(cut, n_steps, confidence_level)
        except Exception:
            continue
        mean = np.asarray(mean, float)[:n_steps]
        lower = np.asarray(lower, float)[:n_steps]
        upper = np.asarray(upper, float)[:n_steps]
        if mean.shape[0] != n_steps or not np.all(np.isfinite(mean)):
            continue

        # Escala MASE: error absoluto medio del paseo aleatorio de un paso en el train
        naive_scale = float(np.mean(np.abs(np.diff(train.values))))
        naive_scale = max(naive_scale, 1e-9)

        origins += 1
        apes.extend(np.abs((y_true - mean) / np.maximum(np.abs(y_true), 1e-8)))
        sqerr.extend((y_true - mean) ** 2)
        scaled.extend(np.abs(y_true - mean) / naive_scale)
        # Planitud: cambio relativo de la media sobre el horizonte
        flats.append(abs(mean[-1] / mean[0] - 1.0) if mean[0] != 0 else 0.0)

        if np.all(np.isfinite(lower)) and np.all(np.isfinite(upper)):
            covered.extend(((y_true >= lower) & (y_true <= upper)).astype(float))
            widths.extend((upper - lower) / np.maximum(np.abs(y_true), 1e-8))
            wink.extend(_winkler(y_true, lower, upper, alpha))
            sigma = np.maximum((upper - mean) / _Z90, 1e-9)
            crps.extend(_crps_gaussian(y_true, mean, sigma))

    if origins == 0:
        return FoldResult(*( [np.nan] * 8 ), 0)

    return FoldResult(
        mape=float(np.mean(apes) * 100),
        mase=float(np.mean(scaled)),
        crps=float(np.mean(crps)) if crps else np.nan,
        winkler=float(np.mean(wink)) if wink else np.nan,
        rmse=float(np.sqrt(np.mean(sqerr))),
        coverage=float(np.mean(covered)) if covered else np.nan,
        rel_width=float(np.mean(widths)) if widths else np.nan,
        flatness=float(np.mean(flats)),
        n_origins=origins,
    )
