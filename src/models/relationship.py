"""Identificación de la relación entre materias primas y equipos.

El análisis busca separar señal de ruido: qué materia prima mueve a cada
equipo, con qué peso y con qué nivel de confianza estadística. La regresión
en niveles es el punto de partida natural para series de precios, pero hay
que validar que la relación no sea espuria. Eso se hace con la prueba de
cointegración de Engle-Granger: si los residuos son estacionarios, la
relación de largo plazo es real aunque las series individualmente no lo sean.

Bajo cointegración los coeficientes del OLS en niveles son súper-consistentes,
de modo que los pesos estimados son válidos. Los errores estándar clásicos,
en cambio, pueden estar sesgados por autocorrelación o heterocedasticidad de
los residuos. Por eso el análisis no se queda en la inferencia ingenua: corre
diagnósticos sobre los residuos, reexpresa la significancia con errores
estándar robustos de Newey-West (HAC) y contrasta con una regresión en
diferencias, que ofrece inferencia limpia para la relación de corto plazo.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm
from statsmodels.stats.diagnostic import acorr_breusch_godfrey, het_breuschpagan
from statsmodels.stats.outliers_influence import variance_inflation_factor
from statsmodels.stats.stattools import durbin_watson, jarque_bera
from statsmodels.tsa.stattools import adfuller

from src.logger import get_logger

logger = get_logger(__name__)

PRICE_COLS = ["Price_X", "Price_Y", "Price_Z"]
ALPHA = 0.05


# ---------------------------------------------------------------------------
# Funciones atómicas
# ---------------------------------------------------------------------------

def adf_test(series: pd.Series) -> dict:
    """Prueba de Dickey-Fuller aumentada para evaluar estacionariedad.

    Un p-valor por debajo de 0.05 rechaza la hipótesis nula de raíz unitaria,
    lo que indica que la serie es estacionaria.

    Args:
        series: Serie temporal sin NaN o con NaN que se eliminarán antes.

    Returns:
        Diccionario con estadístico, p-valor, número de rezagos, valores
        críticos al 1%, 5% y 10%, y un booleano is_stationary.
    """
    clean = series.dropna()
    stat, pval, nlags, _, crit, *_ = adfuller(clean, autolag="AIC")
    return {
        "statistic": float(stat),
        "p_value": float(pval),
        "n_lags": int(nlags),
        "critical_values": {k: float(v) for k, v in crit.items()},
        "is_stationary": bool(pval < ALPHA),
    }


def variance_inflation(df: pd.DataFrame, cols: list[str]) -> pd.Series:
    """Calcula el VIF para detectar multicolinealidad entre regresores.

    Un VIF superior a 10 señala multicolinealidad problemática. Para series
    de precios de materias primas distintas se espera VIF moderado.

    Args:
        df: DataFrame con los regresores como columnas.
        cols: Nombres de las columnas a evaluar.

    Returns:
        Serie de Pandas indexada por nombre de columna con el VIF de cada una.
    """
    X = df[cols].dropna().values
    X_const = np.column_stack([np.ones(len(X)), X])

    vif_vals = [
        float(variance_inflation_factor(X_const, i + 1))
        for i in range(len(cols))
    ]
    result = pd.Series(vif_vals, index=cols, name="VIF")
    for col, val in result.items():
        level = "OK" if val < 10 else "ALTO"
        logger.info("VIF  %s = %.2f  [%s]", col, val, level)
    return result


def estimate_weights(
    df: pd.DataFrame,
    target: str,
    regressors: list[str],
) -> dict:
    """Estima los pesos de cada materia prima sobre un equipo mediante OLS.

    Ajusta un modelo de mínimos cuadrados ordinarios con constante, reporta
    coeficientes y p-valores, y lista cuáles regresores resultan significativos
    al nivel ALPHA.

    Args:
        df: DataFrame diario con todas las columnas necesarias.
        target: Nombre de la columna dependiente (equipo).
        regressors: Lista de columnas regresoras (materias primas).

    Returns:
        Diccionario con coeficientes, p-valores, R², lista de regresores
        significativos y el texto completo del resumen estadístico.
    """
    clean = df[[target] + regressors].dropna()
    X = sm.add_constant(clean[regressors])
    y = clean[target]

    model = sm.OLS(y, X).fit()

    coef = model.params.drop("const", errors="ignore")
    pvals = model.pvalues.drop("const", errors="ignore")

    sig = list(pvals[pvals < ALPHA].index)
    insig = list(pvals[pvals >= ALPHA].index)

    logger.info("--- OLS: %s ---", target)
    logger.info("R2 = %.6f   R2_adj = %.6f   n = %d", model.rsquared, model.rsquared_adj, int(model.nobs))
    for col in regressors:
        marker = "(*)" if col in sig else "   "
        logger.info("  %s  coef=%.4f  p=%.4f %s", col, coef[col], pvals[col], marker)
    if insig:
        logger.info("Regresores no significativos: %s", insig)

    return {
        "target": target,
        "coef": coef,
        "pvalues": pvals,
        "intercept": float(model.params.get("const", 0.0)),
        "r2": float(model.rsquared),
        "r2_adj": float(model.rsquared_adj),
        "n_obs": int(model.nobs),
        "significant_regressors": sig,
        "insignificant_regressors": insig,
        "summary_text": model.summary().as_text(),
    }


def cointegration_test(y: pd.Series, x: pd.DataFrame) -> dict:
    """Prueba de cointegración de Engle-Granger sobre los residuos del OLS.

    El procedimiento tiene dos pasos. Primero ajusta OLS de y sobre x en
    niveles. Luego aplica ADF a los residuos: si son estacionarios, las
    variables cointegran y la relación de largo plazo es genuina, no espuria.

    Args:
        y: Serie dependiente (precio del equipo).
        x: DataFrame con los regresores (materias primas).

    Returns:
        Diccionario con el estadístico ADF sobre los residuos, su p-valor,
        el booleano cointegrated y una cadena de interpretación.
    """
    clean = pd.concat([y, x], axis=1).dropna()
    y_c = clean.iloc[:, 0]
    x_c = clean.iloc[:, 1:]

    model = sm.OLS(y_c, sm.add_constant(x_c)).fit()
    residuals = model.resid

    adf = adf_test(residuals)
    is_coint = adf["p_value"] < ALPHA

    interp = (
        "Cointegración confirmada: relación de largo plazo estable, no espuria."
        if is_coint
        else "No se confirma cointegración; interpretar la regresión en niveles con cautela."
    )
    logger.info(
        "Cointegración %s -> ADF residuos: stat=%.4f  p=%.4f  [%s]",
        y.name,
        adf["statistic"],
        adf["p_value"],
        "COINT" if is_coint else "NO-COINT",
    )
    return {
        "residuals_adf_statistic": adf["statistic"],
        "residuals_adf_pvalue": adf["p_value"],
        "cointegrated": is_coint,
        "interpretation": interp,
    }


def _hac_maxlags(n: int) -> int:
    """Regla práctica de Newey-West para el número de rezagos del HAC."""
    return int(np.floor(4 * (n / 100) ** (2 / 9)))


def ols_diagnostics(df: pd.DataFrame, target: str, regressors: list[str]) -> dict:
    """Verifica los supuestos del OLS y reexpresa la significancia con HAC.

    Bajo cointegración los coeficientes son válidos, pero los errores estándar
    clásicos suponen residuos sin autocorrelación y homocedásticos. Esta
    función prueba esos supuestos y vuelve a calcular los p-valores con errores
    estándar robustos de Newey-West, que son consistentes ante autocorrelación
    y heterocedasticidad.

    Args:
        df: DataFrame diario con todas las columnas necesarias.
        target: Columna dependiente (equipo).
        regressors: Columnas regresoras (materias primas).

    Returns:
        Diccionario con los estadísticos de diagnóstico, los p-valores HAC y
        banderas booleanas de cada supuesto.
    """
    clean = df[[target] + regressors].dropna()
    X = sm.add_constant(clean[regressors])
    y = clean[target]

    ols = sm.OLS(y, X).fit()
    resid = ols.resid
    maxlags = _hac_maxlags(len(clean))
    hac = sm.OLS(y, X).fit(cov_type="HAC", cov_kwds={"maxlags": maxlags})

    dw = float(durbin_watson(resid))
    bg_p = float(acorr_breusch_godfrey(ols, nlags=10)[1])
    bp_p = float(het_breuschpagan(resid, X)[1])
    jb_p = float(jarque_bera(resid)[1])
    hac_pvalues = hac.pvalues.drop("const", errors="ignore")

    sig_hac = list(hac_pvalues[hac_pvalues < ALPHA].index)
    logger.info(
        "Diagnósticos %s  DW=%.3f  BG_p=%.3f  BP_p=%.2e  JB_p=%.2e  sig(HAC)=%s",
        target, dw, bg_p, bp_p, jb_p, sig_hac,
    )
    return {
        "durbin_watson": dw,
        "breusch_godfrey_pvalue": bg_p,
        "breusch_pagan_pvalue": bp_p,
        "jarque_bera_pvalue": jb_p,
        "autocorrelation": bool(bg_p < ALPHA),
        "heteroscedasticity": bool(bp_p < ALPHA),
        "normal_residuals": bool(jb_p >= ALPHA),
        "hac_maxlags": maxlags,
        "hac_pvalues": hac_pvalues.to_dict(),
        "significant_regressors_hac": sig_hac,
    }


def difference_regression(df: pd.DataFrame, target: str, regressors: list[str]) -> dict:
    """Regresión en primeras diferencias con errores estándar robustos.

    Como las series son integradas de orden uno, sus diferencias son
    estacionarias y una regresión sobre ellas no corre riesgo de espuriosidad.
    Sirve de contraste de corto plazo a la relación de largo plazo estimada en
    niveles, con inferencia limpia.

    Args:
        df: DataFrame diario con todas las columnas necesarias.
        target: Columna dependiente (equipo).
        regressors: Columnas regresoras (materias primas).

    Returns:
        Diccionario con coeficientes, p-valores robustos, R² y la lista de
        regresores significativos en el corto plazo.
    """
    diff = df[[target] + regressors].diff().dropna()
    X = sm.add_constant(diff[regressors])
    y = diff[target]

    res = sm.OLS(y, X).fit(cov_type="HAC", cov_kwds={"maxlags": _hac_maxlags(len(diff))})
    coef = res.params.drop("const", errors="ignore")
    pvals = res.pvalues.drop("const", errors="ignore")
    sig = list(pvals[pvals < ALPHA].index)

    logger.info("Corto plazo %s (diferencias)  significativos=%s", target, sig)
    return {
        "coef": coef.to_dict(),
        "pvalues": pvals.to_dict(),
        "r2": float(res.rsquared),
        "significant_regressors": sig,
    }


# ---------------------------------------------------------------------------
# Orquestador principal
# ---------------------------------------------------------------------------

def run_relationship_analysis(
    df: pd.DataFrame,
    output_dir: str | Path | None = None,
) -> dict:
    """Ejecuta el análisis completo de relaciones para ambos equipos.

    Encadena ADF en niveles, VIF, OLS con significancia, y cointegración
    de Engle-Granger. Persiste los artefactos en output_dir si se indica.

    Args:
        df: DataFrame diario con Price_X, Price_Y, Price_Z, Price_Equipo1,
            Price_Equipo2 como columnas.
        output_dir: Carpeta donde guardar los artefactos. Si es None no
            persiste nada.

    Returns:
        Diccionario con todos los resultados estadísticos.
    """
    logger.info("=== Análisis de relaciones estructurales ===")

    # --- Estacionariedad en niveles ---------------------------------------
    logger.info("-- ADF en niveles --")
    adf_results: dict[str, dict] = {}
    all_series = PRICE_COLS + ["Price_Equipo1", "Price_Equipo2"]
    for col in all_series:
        res = adf_test(df[col])
        adf_results[col] = res
        logger.info(
            "ADF  %-16s  stat=% .4f  p=%.4f  estacionaria=%s",
            col, res["statistic"], res["p_value"], res["is_stationary"],
        )

    # --- Multicolinealidad ------------------------------------------------
    logger.info("-- VIF entre regresores --")
    vif = variance_inflation(df, PRICE_COLS)

    # --- OLS en niveles ---------------------------------------------------
    logger.info("-- Regresión OLS en niveles --")
    eq1 = estimate_weights(df, "Price_Equipo1", PRICE_COLS)
    eq2 = estimate_weights(df, "Price_Equipo2", PRICE_COLS)

    # --- Cointegración ----------------------------------------------------
    logger.info("-- Cointegración de Engle-Granger --")
    coint1 = cointegration_test(df["Price_Equipo1"], df[PRICE_COLS])
    coint2 = cointegration_test(df["Price_Equipo2"], df[PRICE_COLS])

    # --- Diagnósticos de OLS e inferencia robusta -------------------------
    logger.info("-- Diagnósticos de residuos e inferencia robusta (HAC) --")
    diag1 = ols_diagnostics(df, "Price_Equipo1", PRICE_COLS)
    diag2 = ols_diagnostics(df, "Price_Equipo2", PRICE_COLS)
    short1 = difference_regression(df, "Price_Equipo1", PRICE_COLS)
    short2 = difference_regression(df, "Price_Equipo2", PRICE_COLS)

    # --- Error de reconstrucción ------------------------------------------
    def mape(actual: pd.Series, predicted: pd.Series) -> float:
        return float((((actual - predicted) / actual).abs()).mean() * 100)

    pred1 = (
        eq1["intercept"]
        + sum(eq1["coef"][c] * df[c] for c in PRICE_COLS)
    )
    pred2 = (
        eq2["intercept"]
        + sum(eq2["coef"][c] * df[c] for c in PRICE_COLS)
    )
    mape1 = mape(df["Price_Equipo1"], pred1)
    mape2 = mape(df["Price_Equipo2"], pred2)
    logger.info("MAPE reconstrucción  Equipo1 = %.2f%%  Equipo2 = %.2f%%", mape1, mape2)

    results = {
        "adf_levels": adf_results,
        "vif": vif.to_dict(),
        "equipo1": {
            "coef": eq1["coef"].to_dict(),
            "pvalues": eq1["pvalues"].to_dict(),
            "intercept": eq1["intercept"],
            "r2": eq1["r2"],
            "r2_adj": eq1["r2_adj"],
            "significant_regressors": eq1["significant_regressors"],
            "mape_reconstruction": mape1,
            "diagnostics": diag1,
            "short_run": short1,
        },
        "equipo2": {
            "coef": eq2["coef"].to_dict(),
            "pvalues": eq2["pvalues"].to_dict(),
            "intercept": eq2["intercept"],
            "r2": eq2["r2"],
            "r2_adj": eq2["r2_adj"],
            "significant_regressors": eq2["significant_regressors"],
            "mape_reconstruction": mape2,
            "diagnostics": diag2,
            "short_run": short2,
        },
        "cointegration_equipo1": coint1,
        "cointegration_equipo2": coint2,
    }

    # --- Persistencia -----------------------------------------------------
    if output_dir is not None:
        out = Path(output_dir)
        out.mkdir(parents=True, exist_ok=True)

        weights_path = out / "relationship_weights.json"
        with open(weights_path, "w", encoding="utf-8") as fh:
            json.dump(results, fh, indent=2, default=float)
        logger.info("Artefacto guardado: %s", weights_path)

        for name, res in [("equipo1", eq1), ("equipo2", eq2)]:
            summary_path = out / f"ols_summary_{name}.txt"
            summary_path.write_text(res["summary_text"], encoding="utf-8")
            logger.info("Resumen OLS guardado: %s", summary_path)

    logger.info("=== Análisis de relaciones completado ===")
    return results


# ---------------------------------------------------------------------------
# Punto de entrada independiente
# ---------------------------------------------------------------------------

def run(config_path: str = "config/config.yaml") -> dict:
    """Carga los datos procesados y ejecuta el análisis de relaciones."""
    from src.config import load_config

    config = load_config(config_path)
    daily_path = Path(config.paths.processed) / "series_diarias.csv"

    if not daily_path.exists():
        raise FileNotFoundError(
            f"No se encontraron datos procesados en {daily_path}. "
            "Ejecute primero la Etapa 1 con src.pipeline."
        )

    df = pd.read_csv(daily_path, parse_dates=["Date"], index_col="Date")
    return run_relationship_analysis(df, output_dir=config.paths.models)


if __name__ == "__main__":
    run()
