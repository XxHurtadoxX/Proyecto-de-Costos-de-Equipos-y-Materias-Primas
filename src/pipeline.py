"""Orquestación de punta a punta del pipeline.

Encadena ingesta, limpieza, validación, ingeniería de variables, estimación
de la relación, pronóstico y evaluación. Cada etapa puede ejecutarse de forma
aislada; este módulo coordina el orden y la persistencia de los artefactos.
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd

from src.config import load_config
from src.data.clean import align_calendar, handle_missing
from src.data.ingest import read_consolidated, read_series
from src.data.validation import validate_prices
from src.features.build_features import make_lags, to_monthly
from src.logger import get_logger

logger = get_logger(__name__)

PRICE_COLS = ["Price_X", "Price_Y", "Price_Z"]
ALL_COLS = PRICE_COLS + ["Price_Equipo1", "Price_Equipo2"]


def run_stage1(config_path: str = "config/config.yaml") -> pd.DataFrame:
    """Etapa 1: ingesta, limpieza, validación e ingeniería de variables.

    Lee los tres archivos crudos de materias primas, los alinea al calendario
    del histórico consolidado, imputa faltantes, valida la calidad y genera
    los datasets diario y mensual en data/processed/.

    Args:
        config_path: Ruta al archivo de configuración YAML.

    Returns:
        DataFrame diario limpio con las cinco series alineadas.
    """
    config = load_config(config_path)

    raw_dir = Path(config.paths.raw)
    processed_dir = Path(config.paths.processed)
    processed_dir.mkdir(parents=True, exist_ok=True)

    Path(config.paths.models).mkdir(parents=True, exist_ok=True)
    Path(config.paths.figures).mkdir(parents=True, exist_ok=True)

    logger.info("=== Etapa 1: ingesta y limpieza ===")

    # --- Ingesta ----------------------------------------------------------
    x = read_series(raw_dir / "X.csv", "Price_X")
    y = read_series(raw_dir / "Y.csv", "Price_Y")
    z = read_series(raw_dir / "Z.csv", "Price_Z")

    historico = read_consolidated(raw_dir / "historico_equipos.csv")

    # --- Alineación de las materias primas --------------------------------
    # Se usa el índice del histórico como referencia de fechas. De esa forma,
    # las series quedan sobre el mismo calendario de días hábiles que los
    # precios de los equipos, que es el dato que se va a modelar.
    materias = align_calendar([x, y, z], freq="D")

    ref_start = historico.index.min()
    ref_end = historico.index.max()
    materias = materias.loc[ref_start:ref_end]
    logger.info(
        "Materias primas recortadas al rango del histórico: %s -> %s",
        ref_start.date(),
        ref_end.date(),
    )

    # Reindexar al índice exacto del histórico para asegurar alineación perfecta
    materias = materias.reindex(historico.index)

    # --- Imputación -------------------------------------------------------
    materias = handle_missing(materias)

    # --- Unión con los equipos --------------------------------------------
    equipos = historico[["Price_Equipo1", "Price_Equipo2"]]
    daily = materias.join(equipos, how="inner")

    # Segunda pasada de imputación por si la unión introdujo algún hueco
    daily = handle_missing(daily)

    # --- Validación -------------------------------------------------------
    validate_prices(daily, ALL_COLS)

    # --- Persistencia del dataset diario ----------------------------------
    daily_path = processed_dir / "series_diarias.csv"
    daily.to_csv(daily_path)
    logger.info("Dataset diario guardado: %s  (%d filas)", daily_path, len(daily))

    # --- Frecuencia mensual -----------------------------------------------
    monthly = to_monthly(daily[PRICE_COLS])
    monthly_path = processed_dir / "series_mensuales.csv"
    monthly.to_csv(monthly_path)
    logger.info("Dataset mensual guardado: %s  (%d filas)", monthly_path, len(monthly))

    # --- Rezagos para el modelo ML ----------------------------------------
    horizon = config.forecast.horizon_months
    monthly_with_lags = make_lags(monthly, PRICE_COLS, horizon)
    lags_path = processed_dir / "series_mensuales_con_rezagos.csv"
    monthly_with_lags.to_csv(lags_path)
    logger.info(
        "Dataset mensual con rezagos guardado: %s  (%d columnas)",
        lags_path,
        len(monthly_with_lags.columns),
    )

    logger.info("=== Etapa 1 completada sin errores ===")
    return daily


def run_stage2(config_path: str = "config/config.yaml") -> dict:
    """Etapa 2: identificación de la relación estructural entre insumos y equipos."""
    from src.models.relationship import run_relationship_analysis

    config = load_config(config_path)
    daily_path = Path(config.paths.processed) / "series_diarias.csv"
    df = pd.read_csv(daily_path, parse_dates=["Date"], index_col="Date")
    return run_relationship_analysis(df, output_dir=config.paths.models)


def run_stage3(config_path: str = "config/config.yaml") -> dict:
    """Etapa 3: pronóstico mensual y diario con intervalos y backtesting."""
    from src.evaluation.backtest import run_backtest_analysis
    from src.models.forecast import run_daily_forecast_analysis, run_forecast_analysis

    logger.info("=== Etapa 3: pronóstico y backtesting ===")
    forecast_results = run_forecast_analysis(config_path)
    daily_results = run_daily_forecast_analysis(config_path)
    backtest_results = run_backtest_analysis(config_path)
    return {
        "forecast": forecast_results,
        "forecast_daily": daily_results,
        "backtest": backtest_results,
    }


def run(config_path: str = "config/config.yaml") -> None:
    """Ejecuta el flujo completo según la configuración."""
    config = load_config(config_path)
    logger.info("Pipeline iniciado con estrategia %s", config.model.strategy)

    run_stage1(config_path)
    run_stage2(config_path)
    run_stage3(config_path)

    logger.info("Pipeline completo hasta Etapa 3.")
    # Las etapas 4 a 7 se incorporan en fases posteriores.


if __name__ == "__main__":
    run()
