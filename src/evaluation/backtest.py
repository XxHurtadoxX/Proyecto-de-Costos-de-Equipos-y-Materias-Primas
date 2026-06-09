"""Backtesting y métricas con respeto estricto del orden temporal.

Nunca se usa validación cruzada aleatoria para series de tiempo porque
permitiría entrenar con datos del futuro. La evaluación usa un backtest de
origen móvil con ventana expandible y muchos orígenes consecutivos, lo que
replica el escenario real (el modelo solo conoce el pasado en cada pronóstico)
y, al promediar sobre alrededor de cien orígenes, produce métricas mucho más
estables que una validación de pocos cortes.

La línea base es la Media Móvil Simple de 3 meses (SMA3): el método que aún
usan las empresas sin analítica predictiva, que presupuestan el próximo
periodo con el promedio del trimestre anterior desde una hoja de cálculo.
Compararse contra ella cuantifica el valor real de adoptar un modelo de
series de tiempo frente a la práctica tradicional.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd

from scipy import stats

from src.logger import get_logger
from src.models.base import BaseForecastModel

logger = get_logger(__name__)

_SMA3_WINDOW = 3  # meses: promedio del último trimestre (práctica tradicional)
_Z90 = float(stats.norm.ppf(0.95))  # z del IC 90%, para derivar sigma del intervalo


def metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    """Calcula MAE, RMSE y MAPE sobre arrays de igual longitud.

    Args:
        y_true: Valores reales.
        y_pred: Valores predichos.

    Returns:
        Diccionario con las tres métricas.
    """
    err = y_true - y_pred
    mae = float(np.mean(np.abs(err)))
    rmse = float(np.sqrt(np.mean(err ** 2)))
    mape = float(np.mean(np.abs(err) / np.maximum(np.abs(y_true), 1e-8)) * 100)
    return {"MAE": mae, "RMSE": rmse, "MAPE": mape}


def crps_gaussian(y: np.ndarray, mu: np.ndarray, sigma: np.ndarray) -> np.ndarray:
    """CRPS en forma cerrada para una predictiva gaussiana N(mu, sigma).

    El CRPS (Continuous Ranked Probability Score) es un score propio que evalúa
    toda la distribución predictiva: penaliza a la vez el sesgo y la dispersión.
    Más bajo es mejor. Se usa la desviación implícita en el intervalo del modelo.
    """
    sigma = np.maximum(sigma, 1e-9)
    z = (y - mu) / sigma
    return sigma * (z * (2 * stats.norm.cdf(z) - 1) + 2 * stats.norm.pdf(z) - 1 / np.sqrt(np.pi))


def winkler_score(y: np.ndarray, lower: np.ndarray, upper: np.ndarray, alpha: float) -> np.ndarray:
    """Winkler / Interval Score para un IC de nivel 1-alpha (Gneiting & Raftery 2007).

    Premia intervalos angostos pero suma una penalización de peso 2/alpha cada
    vez que el valor real cae fuera del intervalo. Más bajo es mejor.
    """
    width = upper - lower
    score = width.astype(float).copy()
    below = y < lower
    above = y > upper
    score[below] += (2.0 / alpha) * (lower[below] - y[below])
    score[above] += (2.0 / alpha) * (y[above] - upper[above])
    return score


def baseline_sma3(series: pd.Series, window: int = _SMA3_WINDOW) -> pd.Series:
    """Línea base SMA3: promedio móvil simple de los últimos 3 meses.

    Representa la práctica de las empresas sin analítica predictiva, que
    proyectan el próximo periodo con el promedio del trimestre reciente.
    Sirve de referencia para cuantificar cuánto aporta el modelo propuesto.
    """
    return series.rolling(window).mean()


def rolling_backtest(
    series: pd.Series,
    model_factory: Callable[[], BaseForecastModel],
    horizon: int,
    min_train: int = 96,
    step: int = 1,
    confidence_level: float = 0.90,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Backtesting de origen móvil con ventana de entrenamiento expandible.

    En lugar de un puñado de cortes, evalúa el modelo en muchos orígenes
    consecutivos: empieza con min_train meses, predice horizon pasos, avanza el
    origen un paso y repite hasta el final de la serie. Con la historia mensual
    disponible esto produce alrededor de cien evaluaciones por serie, lo que da
    estimaciones de error mucho más estables que una validación de pocos folds.
    En cada origen compara contra SMA3, el promedio de los últimos 3 meses del
    entrenamiento, mantenido constante para todo el horizonte.

    Args:
        series: Serie mensual completa.
        model_factory: Callable sin argumentos que devuelve una nueva instancia
            del modelo a evaluar.
        horizon: Número de pasos a predecir en cada origen.
        min_train: Tamaño mínimo de la ventana de entrenamiento inicial.
        step: Cada cuántos meses se desplaza el origen (1 = todos).
        confidence_level: Nivel de confianza para los intervalos del modelo.

    Returns:
        Tupla (model_metrics_df, sma3_metrics_df) con una fila por origen y
        columnas MAE, RMSE, MAPE.
    """
    n = len(series)
    model_rows: list[dict] = []
    sma3_rows: list[dict] = []
    origin = 0

    for cut in range(min_train, n, step):
        train = series.iloc[:cut]
        test = series.iloc[cut:cut + horizon]
        n_compare = min(horizon, len(test))
        if n_compare < 1:
            break

        try:
            model = model_factory()
            model.fit(train)
            fc = model.predict(horizon=n_compare, confidence_level=confidence_level)
            y_pred = fc["mean"].values[:n_compare]
            lower = fc["lower"].values[:n_compare]
            upper = fc["upper"].values[:n_compare]
        except Exception as exc:
            logger.warning("Origen en t=%d: fallo del modelo (%s). Se omite.", cut, exc)
            continue

        y_true = test.values[:n_compare]

        # Línea base SMA3: promedio del último trimestre, mantenido constante
        sma3_val = float(train.iloc[-_SMA3_WINDOW:].mean())
        sma3_pred = np.full(n_compare, sma3_val)

        # Escala de MASE: error del paseo aleatorio de un paso en el entrenamiento.
        naive_scale = max(float(np.mean(np.abs(np.diff(train.values)))), 1e-9)
        alpha = 1 - confidence_level

        origin += 1
        fold_model = metrics(y_true, y_pred)
        fold_sma3 = metrics(y_true, sma3_pred)
        # Métricas adicionales: MASE (vs paseo aleatorio), cobertura, scores propios.
        fold_model["MASE"] = float(np.mean(np.abs(y_true - y_pred)) / naive_scale)
        fold_model["Coverage"] = float(np.mean((y_true >= lower) & (y_true <= upper)))
        fold_model["Winkler"] = float(np.mean(winkler_score(y_true, lower, upper, alpha)))
        sigma = np.maximum((upper - y_pred) / _Z90, 1e-9)
        fold_model["CRPS"] = float(np.mean(crps_gaussian(y_true, y_pred, sigma)))
        fold_model["Flatness"] = float(abs(y_pred[-1] / y_pred[0] - 1.0)) if y_pred[0] else 0.0
        fold_sma3["MASE"] = float(np.mean(np.abs(y_true - sma3_pred)) / naive_scale)
        fold_model["fold"] = origin
        fold_sma3["fold"] = origin
        model_rows.append(fold_model)
        sma3_rows.append(fold_sma3)

    logger.info(
        "Backtest de origen móvil: %d orígenes evaluados (min_train=%d, step=%d)",
        origin, min_train, step,
    )
    model_df = pd.DataFrame(model_rows).set_index("fold")
    sma3_df = pd.DataFrame(sma3_rows).set_index("fold")
    return model_df, sma3_df


def run_backtest_analysis(
    config_path: str = "config/config.yaml",
) -> dict:
    """Ejecuta el backtesting completo para las tres materias primas.

    Carga la serie mensual limpia, corre rolling_backtest por cada insumo y
    compara las métricas medias del modelo frente a la línea base SMA3.
    Persiste los resultados en models/.

    Args:
        config_path: Ruta al archivo de configuración YAML.

    Returns:
        Diccionario con métricas promedio por materia prima para modelo y SMA3.
    """
    from src.config import load_config
    from src.models.factory import build_material_model

    config = load_config(config_path)
    processed_dir = Path(config.paths.processed)
    models_dir = Path(config.paths.models)

    monthly_path = processed_dir / "series_mensuales.csv"
    if not monthly_path.exists():
        raise FileNotFoundError(
            f"Serie mensual no encontrada en {monthly_path}. "
            "Ejecute primero la Etapa 1."
        )

    monthly = pd.read_csv(monthly_path, parse_dates=["Date"], index_col="Date")
    monthly = monthly.asfreq("MS")

    horizon = config.forecast.horizon_months
    confidence_level = config.forecast.confidence_level
    default_strategy = config.model.strategy
    per_material = config.model.per_material

    logger.info("=== Backtesting de origen móvil (horizonte %d meses) ===", horizon)

    summary: dict[str, dict] = {}
    material_cols = ["Price_X", "Price_Y", "Price_Z"]

    for col in material_cols:
        strat = per_material.get(col, default_strategy)
        logger.info("-- %s (estrategia '%s') --", col, strat)
        series = monthly[col]

        model_factory = (
            lambda col=col, strat=strat: build_material_model(
                strat, col, monthly, **config.model.params
            )
        )

        model_df, sma3_df = rolling_backtest(
            series,
            model_factory=model_factory,
            horizon=horizon,
            min_train=96,
            step=1,
            confidence_level=confidence_level,
        )

        model_mean = model_df.mean().to_dict()
        sma3_mean = sma3_df.mean().to_dict()

        logger.info(
            "%s  Modelo -> MAE=%.3f  RMSE=%.3f  MAPE=%.2f%%",
            col, model_mean["MAE"], model_mean["RMSE"], model_mean["MAPE"],
        )
        logger.info(
            "%s  SMA3   -> MAE=%.3f  RMSE=%.3f  MAPE=%.2f%%",
            col, sma3_mean["MAE"], sma3_mean["RMSE"], sma3_mean["MAPE"],
        )

        reduccion_mape = (
            (sma3_mean["MAPE"] - model_mean["MAPE"]) / sma3_mean["MAPE"] * 100
        )
        logger.info(
            "%s  Reduccion MAPE vs SMA3: %.1f%%", col, reduccion_mape
        )

        summary[col] = {
            "model": {k: round(v, 4) for k, v in model_mean.items()},
            "sma3": {k: round(v, 4) for k, v in sma3_mean.items()},
            "mape_reduction_pct": round(reduccion_mape, 2),
        }

    # Persistir
    results_path = models_dir / "backtest_metrics.json"
    with open(results_path, "w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2)
    logger.info("Métricas de backtesting guardadas: %s", results_path)

    logger.info("=== Backtesting completado ===")
    return summary


if __name__ == "__main__":
    run_backtest_analysis()
