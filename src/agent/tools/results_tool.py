"""Herramienta que expone los resultados del modelo al agente.

Carga los artefactos generados por el pipeline, los formatea como texto
y los devuelve al agente para que pueda responder preguntas concretas sobre
pesos, pronósticos e intervalos sin necesidad de leer archivos directamente.
"""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from src.agent.tools.base_tool import BaseTool
from src.logger import get_logger

logger = get_logger(__name__)


class ResultsTool(BaseTool):
    name = "consultar_resultados"
    description = (
        "Devuelve los pesos estructurales estimados, el pronóstico mensual de las "
        "materias primas y de los equipos con sus intervalos de confianza, y las "
        "métricas de backtesting del modelo. Úsala cuando la pregunta sea sobre "
        "cifras, pesos, proyecciones o desempeño del modelo."
    )

    def __init__(self, models_dir: str | Path, processed_dir: str | Path) -> None:
        self._models = Path(models_dir)
        self._processed = Path(processed_dir)

    def run(self, query: str) -> str:
        """Carga los artefactos y devuelve la sección relevante según la consulta."""
        query_lower = query.lower()
        parts: list[str] = []

        # Pesos estructurales
        if any(w in query_lower for w in ["peso", "coef", "relacion", "relación", "ols", "formula", "fórmula", "impacto", "explica"]):
            parts.append(self._weights_text())

        # Pronóstico (incluye histórico reciente para comparar dirección)
        if any(w in query_lower for w in [
            "pronostico", "pronóstico", "forecast", "proyec", "sept", "oct", "nov",
            "2023", "futuro", "espera", "costo", "sube", "subir", "baja", "bajar",
            "aumenta", "disminuye", "tendencia", "anterior", "antes", "compar",
            "evolu", "historico", "histórico", "pasado", "observado",
        ]):
            parts.append(self._forecast_text())

        # Backtesting / métricas
        if any(w in query_lower for w in ["backtest", "error", "mape", "rmse", "mae", "precision", "precisión", "desempeño", "modelo", "sma3", "promedio movil", "linea base"]):
            parts.append(self._backtest_text())

        # Si no coincidió nada específico, devuelve todo
        if not parts:
            parts = [self._weights_text(), self._forecast_text(), self._backtest_text()]

        return "\n\n".join(parts)

    # ------------------------------------------------------------------
    def _weights_text(self) -> str:
        path = self._models / "relationship_weights.json"
        if not path.exists():
            return "Artefacto de pesos no encontrado. Ejecute el pipeline primero."
        data = json.loads(path.read_text(encoding="utf-8"))

        e1 = data["equipo1"]
        e2 = data["equipo2"]

        return (
            "=== Relación estructural estimada ===\n"
            f"Equipo 1 = {e1['coef']['Price_X']:.3f}*X + {e1['coef']['Price_Y']:.3f}*Y "
            f"+ {e1['coef']['Price_Z']:.6f}*Z + ({e1['intercept']:.3f})\n"
            f"  R2 = {e1['r2']:.4f}  |  MAPE reconstrucción = {e1['mape_reconstruction']:.2f}%\n"
            f"  Variables significativas: {e1['significant_regressors']}\n"
            f"  Z no es significativa para Equipo 1 (p ~= 0.999)\n\n"
            f"Equipo 2 = {e2['coef']['Price_X']:.3f}*X + {e2['coef']['Price_Y']:.3f}*Y "
            f"+ {e2['coef']['Price_Z']:.3f}*Z + ({e2['intercept']:.3f})\n"
            f"  R2 = {e2['r2']:.4f}  |  MAPE reconstrucción = {e2['mape_reconstruction']:.2f}%\n"
            f"  Variables significativas: {e2['significant_regressors']}\n\n"
            "Cointegración confirmada en ambos equipos (p ~= 0): la relación de largo plazo es genuina."
        )

    def _forecast_text(self) -> str:
        path = self._models / "forecast_summary.json"
        if not path.exists():
            return "Artefacto de pronóstico no encontrado. Ejecute el pipeline primero."
        data = json.loads(path.read_text(encoding="utf-8"))

        parts = [self._recent_observed_text()]
        lines = ["=== Pronóstico mensual (IC 90%) ==="]
        for name, fc in data.items():
            label = name.replace("Price_", "").replace("equipo", "Equipo ")
            lines.append(f"\n{label}:")
            for i, date in enumerate(fc["dates"]):
                lines.append(
                    f"  {date}  media={fc['mean'][i]:.2f}  "
                    f"IC=[{fc['lower'][i]:.2f} - {fc['upper'][i]:.2f}]"
                )
        parts.append("\n".join(lines))
        return "\n\n".join(p for p in parts if p)

    def _recent_observed_text(self) -> str:
        """Últimos meses observados de las cinco series, para comparar dirección.

        Sin este contexto el agente no puede decir si un costo sube o baja
        respecto al pasado: solo vería el pronóstico hacia adelante.
        """
        path = self._processed / "series_diarias.csv"
        if not path.exists():
            return ""
        try:
            df = pd.read_csv(path, parse_dates=["Date"], index_col="Date")
            monthly = df.resample("MS").mean().tail(5)
        except Exception:
            return ""

        etiquetas = {
            "Price_X": "X", "Price_Y": "Y", "Price_Z": "Z",
            "Price_Equipo1": "Equipo 1", "Price_Equipo2": "Equipo 2",
        }
        lines = ["=== Valores observados recientes (promedio mensual) ==="]
        for col, label in etiquetas.items():
            if col in monthly.columns:
                serie = "  ".join(
                    f"{idx.strftime('%Y-%m')}={monthly[col].iloc[i]:.2f}"
                    for i, idx in enumerate(monthly.index)
                )
                lines.append(f"{label}: {serie}")
        lines.append(
            "El pronóstico arranca en 2023-09. Para responder si un costo sube o baja, "
            "compara la media pronosticada contra el último valor observado (2023-08)."
        )
        return "\n".join(lines)

    def _backtest_text(self) -> str:
        path = self._models / "backtest_metrics.json"
        if not path.exists():
            return "Artefacto de backtesting no encontrado."
        data = json.loads(path.read_text(encoding="utf-8"))

        lines = [
            "=== Métricas de backtesting (sistema VECM cointegrado, origen móvil ~68 orígenes) ===",
            "MASE<1 sería mejor que el paseo aleatorio; a 3 meses ~2 es lo esperable. "
            "CRPS y Winkler evalúan el intervalo (más bajo es mejor).",
        ]
        for col, v in data.items():
            label = col.replace("Price_", "")
            m, n = v["model"], v["sma3"]
            extra = ""
            if "MASE" in m:
                cov = m.get("Coverage")
                extra = (
                    f"  MASE={m['MASE']:.2f}  CRPS={m.get('CRPS', float('nan')):.1f}  "
                    f"Winkler={m.get('Winkler', float('nan')):.1f}"
                    + (f"  Cobertura90={cov:.0%}" if cov is not None else "")
                )
            lines.append(
                f"{label}  MAPE={m['MAPE']:.1f}% (SMA3 {n['MAPE']:.1f}%, "
                f"reducción {v['mape_reduction_pct']:.1f}%){extra}"
            )
        return "\n".join(lines)
