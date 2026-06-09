"""Proyección del costo de los equipos hacia el futuro.

Estrategia en dos pasos. Primero cada materia prima se pronostica de forma
univariada con el modelo configurado. Luego esos pronósticos se propagan a
través de la relación estructural estimada en la etapa anterior. La
incertidumbre de cada insumo se traslada a los equipos por simulación Monte
Carlo, lo que produce intervalos de confianza coherentes con el horizonte
elegido y con la variabilidad propia de cada serie.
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

MATERIAL_COLS = ["Price_X", "Price_Y", "Price_Z"]
N_SIM = 10_000


def forecast_materials(
    series_by_material: dict[str, pd.Series],
    make_model: Callable[[str], BaseForecastModel],
    horizon: int,
    confidence_level: float,
) -> dict[str, pd.DataFrame]:
    """Pronostica cada materia prima con el modelo configurado para ella.

    Args:
        series_by_material: Diccionario {nombre: pd.Series mensual}.
        make_model: Callable que, dado el nombre de la materia prima, devuelve
            una instancia nueva del modelo asignado a esa serie.
        horizon: Pasos a proyectar (meses).
        confidence_level: Nivel de confianza para los intervalos.

    Returns:
        Diccionario {nombre: DataFrame con columnas mean, lower, upper}.
    """
    results: dict[str, pd.DataFrame] = {}
    for name, series in series_by_material.items():
        logger.info("Ajustando modelo para %s ...", name)
        model = make_model(name)
        model.fit(series)
        fc = model.predict(horizon=horizon, confidence_level=confidence_level)
        fc.index.name = "Date"
        results[name] = fc
        logger.info(
            "%s: media pronosticada %s",
            name,
            np.round(fc["mean"].values, 2),
        )
    return results


def propagate_to_equipment(
    material_forecasts: dict[str, pd.DataFrame],
    weights: dict,
    confidence_level: float,
    n_simulations: int = N_SIM,
) -> dict[str, pd.DataFrame]:
    """Combina los pronósticos de insumos en el costo esperado de cada equipo.

    Para cada paso del horizonte, simula n_simulations trayectorias de cada
    materia prima asumiendo distribución normal con la media y el intervalo
    del modelo ARIMA. Aplica los pesos OLS para obtener la distribución del
    costo del equipo y reporta media e intervalo empírico.

    Args:
        material_forecasts: Resultado de forecast_materials.
        weights: Diccionario con claves equipo1/equipo2, cada una con coef e
            intercept tal como los devuelve run_relationship_analysis.
        confidence_level: Nivel de confianza para los intervalos del equipo.
        n_simulations: Número de trayectorias Monte Carlo por paso.

    Returns:
        Diccionario {nombre_equipo: DataFrame con columnas mean, lower, upper}.
    """
    alpha_half = (1 - confidence_level) / 2
    z_score = float(stats.norm.ppf(1 - alpha_half))

    # Fechas del horizonte (iguales para todos los insumos)
    dates = next(iter(material_forecasts.values())).index
    horizon = len(dates)

    rng = np.random.default_rng(42)
    equipment_results: dict[str, pd.DataFrame] = {}

    for equipo_key, eq_info in weights.items():
        coef: dict[str, float] = eq_info["coef"]
        intercept: float = float(eq_info.get("intercept", 0.0))

        means, lowers, uppers = [], [], []

        for i in range(horizon):
            # Muestras acumuladas del costo del equipo en el paso i
            eq_samples = np.full(n_simulations, intercept)

            for mat_name, mat_fc in material_forecasts.items():
                mat_mean = float(mat_fc["mean"].iloc[i])
                mat_upper = float(mat_fc["upper"].iloc[i])
                # Derivar desviación estándar del intervalo ARIMA
                mat_std = max((mat_upper - mat_mean) / z_score, 1e-6)
                mat_samples = rng.normal(mat_mean, mat_std, n_simulations)
                w = float(coef.get(mat_name, 0.0))
                eq_samples += w * mat_samples

            means.append(float(np.mean(eq_samples)))
            lowers.append(float(np.quantile(eq_samples, alpha_half)))
            uppers.append(float(np.quantile(eq_samples, 1 - alpha_half)))

        equipment_results[equipo_key] = pd.DataFrame(
            {"mean": means, "lower": lowers, "upper": uppers},
            index=dates,
        )
        logger.info(
            "%s: media pronosticada %s",
            equipo_key,
            np.round(means, 2),
        )

    return equipment_results


def run_forecast_analysis(config_path: str = "config/config.yaml") -> dict:
    """Carga los artefactos de las etapas anteriores y produce el pronóstico.

    Lee la serie mensual limpia y los pesos de la relación estructural, ajusta
    un modelo por cada materia prima, propaga los pronósticos a los equipos
    y persiste todos los resultados en data/processed/ y models/.

    Args:
        config_path: Ruta al archivo de configuración YAML.

    Returns:
        Diccionario con los DataFrames de pronóstico de materias primas y equipos.
    """
    from src.config import load_config
    from src.models.factory import build_material_model

    config = load_config(config_path)
    processed_dir = Path(config.paths.processed)
    models_dir = Path(config.paths.models)

    # --- Cargar datos mensuales -------------------------------------------
    monthly_path = processed_dir / "series_mensuales.csv"
    if not monthly_path.exists():
        raise FileNotFoundError(
            f"Serie mensual no encontrada en {monthly_path}. "
            "Ejecute primero la Etapa 1."
        )
    monthly = pd.read_csv(monthly_path, parse_dates=["Date"], index_col="Date")
    monthly = monthly[MATERIAL_COLS]

    # Garantizar que el índice tiene la frecuencia correcta para statsmodels
    monthly = monthly.asfreq("MS")

    # --- Cargar pesos estructurales ---------------------------------------
    weights_path = models_dir / "relationship_weights.json"
    if not weights_path.exists():
        raise FileNotFoundError(
            f"Pesos no encontrados en {weights_path}. "
            "Ejecute primero la Etapa 2."
        )
    with open(weights_path, "r", encoding="utf-8") as fh:
        rel = json.load(fh)
    weights = {
        "equipo1": rel["equipo1"],
        "equipo2": rel["equipo2"],
    }

    horizon = config.forecast.horizon_months
    confidence_level = config.forecast.confidence_level
    default_strategy = config.model.strategy
    per_material = config.model.per_material

    def make_model(name: str):
        strat = per_material.get(name, default_strategy)
        return build_material_model(strat, name, monthly, **config.model.params)

    logger.info("=== Etapa 3: pronóstico mensual (horizonte %d meses) ===", horizon)
    for col in MATERIAL_COLS:
        logger.info("  %s -> estrategia '%s'", col, per_material.get(col, default_strategy))

    # --- Pronóstico de materias primas ------------------------------------
    series_by_material = {col: monthly[col] for col in MATERIAL_COLS}
    mat_forecasts = forecast_materials(
        series_by_material, make_model, horizon, confidence_level
    )

    # --- Propagación a equipos -------------------------------------------
    eq_forecasts = propagate_to_equipment(
        mat_forecasts, weights, confidence_level
    )

    # --- Persistencia -----------------------------------------------------
    _save_forecasts(mat_forecasts, eq_forecasts, processed_dir, models_dir)

    logger.info("=== Pronóstico completado ===")
    return {"materials": mat_forecasts, "equipment": eq_forecasts}


def run_daily_forecast_analysis(config_path: str = "config/config.yaml") -> dict:
    """Pronóstico diario de corto plazo para las gráficas interactivas.

    A diferencia del pronóstico mensual, que es el de planeación presupuestal,
    este produce una trayectoria diaria de las materias primas y de los equipos
    sobre el horizonte configurado en días hábiles. Cada materia prima se ajusta
    con ARIMA sobre logaritmo a frecuencia diaria y se propaga a los equipos con
    la misma simulación Monte Carlo. Sirve para visualizar la dinámica de corto
    plazo; no reemplaza al pronóstico mensual.

    Args:
        config_path: Ruta al archivo de configuración YAML.

    Returns:
        Diccionario con los DataFrames de pronóstico diario de materias y equipos.
    """
    from src.config import load_config

    config = load_config(config_path)
    processed_dir = Path(config.paths.processed)
    models_dir = Path(config.paths.models)

    daily_path = processed_dir / "series_diarias.csv"
    if not daily_path.exists():
        raise FileNotFoundError(
            f"Serie diaria no encontrada en {daily_path}. Ejecute primero la Etapa 1."
        )
    daily = pd.read_csv(daily_path, parse_dates=["Date"], index_col="Date")

    # Frecuencia de día hábil para que el pronóstico tenga fechas válidas.
    daily = daily.asfreq("B").ffill()

    weights_path = models_dir / "relationship_weights.json"
    if not weights_path.exists():
        raise FileNotFoundError(
            f"Pesos no encontrados en {weights_path}. Ejecute primero la Etapa 2."
        )
    with open(weights_path, "r", encoding="utf-8") as fh:
        rel = json.load(fh)
    weights = {"equipo1": rel["equipo1"], "equipo2": rel["equipo2"]}

    horizon_days = config.forecast.horizon_days
    confidence_level = config.forecast.confidence_level
    # El diario puede usar una estrategia propia: en el corto plazo se busca
    # dinámica (curvatura), mientras que el mensual admite estabilidad. Si no se
    # define daily_strategy, se reutiliza la estrategia mensual.
    daily_strategy = config.model.daily_strategy or config.model.strategy
    daily_params = config.model.daily_params or config.model.params

    logger.info(
        "=== Pronóstico diario (horizonte %d días hábiles, estrategia '%s') ===",
        horizon_days, daily_strategy,
    )

    # Las tres materias se proyectan con la estrategia diaria configurada,
    # ajustada a frecuencia de día hábil.
    from src.models.factory import build_material_model

    daily_materials = daily[MATERIAL_COLS]

    def make_model(name: str):
        return build_material_model(daily_strategy, name, daily_materials, **daily_params)

    series_by_material = {col: daily[col] for col in MATERIAL_COLS}
    mat_forecasts = forecast_materials(
        series_by_material, make_model, horizon_days, confidence_level
    )
    eq_forecasts = propagate_to_equipment(mat_forecasts, weights, confidence_level)

    _save_forecasts(
        mat_forecasts, eq_forecasts, processed_dir, models_dir, suffix="_daily"
    )

    logger.info("=== Pronóstico diario completado ===")
    return {"materials": mat_forecasts, "equipment": eq_forecasts}


def _save_forecasts(
    mat_forecasts: dict[str, pd.DataFrame],
    eq_forecasts: dict[str, pd.DataFrame],
    processed_dir: Path,
    models_dir: Path,
    suffix: str = "",
) -> None:
    """Persiste los pronósticos como CSV y como JSON."""
    # Materias primas: una fila por fecha, columnas mean/lower/upper por insumo
    mat_frames = []
    for name, fc in mat_forecasts.items():
        fc_named = fc.copy()
        fc_named.columns = [f"{name}_{c}" for c in fc.columns]
        mat_frames.append(fc_named)

    mat_df = pd.concat(mat_frames, axis=1)
    mat_path = processed_dir / f"forecast_materiales{suffix}.csv"
    mat_df.to_csv(mat_path)
    logger.info("Pronóstico materias primas guardado: %s", mat_path)

    # Equipos
    eq_frames = []
    for name, fc in eq_forecasts.items():
        fc_named = fc.copy()
        fc_named.columns = [f"{name}_{c}" for c in fc.columns]
        eq_frames.append(fc_named)

    eq_df = pd.concat(eq_frames, axis=1)
    eq_path = processed_dir / f"forecast_equipos{suffix}.csv"
    eq_df.to_csv(eq_path)
    logger.info("Pronóstico equipos guardado: %s", eq_path)

    # JSON compacto para el agente y la app
    summary: dict = {}
    for name, fc in {**mat_forecasts, **eq_forecasts}.items():
        summary[name] = {
            "dates": [str(d.date()) for d in fc.index],
            "mean": fc["mean"].round(2).tolist(),
            "lower": fc["lower"].round(2).tolist(),
            "upper": fc["upper"].round(2).tolist(),
        }
    json_path = models_dir / f"forecast_summary{suffix}.json"
    with open(json_path, "w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2)
    logger.info("Resumen JSON guardado: %s", json_path)


if __name__ == "__main__":
    run_forecast_analysis()
