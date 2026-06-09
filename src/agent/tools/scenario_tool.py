"""Herramienta de costo proyectado y simulación de escenarios.

Responde dos clases de preguntas, ambas conscientes del horizonte temporal:

  - Pronóstico puro:  "¿cuál será el costo del Equipo 1 dentro de 2 meses?"
  - Escenario/shock:  "¿y si X sube un 50% el próximo mes?"

La herramienta consulta el endpoint desplegado en Azure Functions, que
implementa la arquitectura de dos etapas (pronóstico de materias primas ->
modelo estructural de costo). Toma los precios proyectados de X, Y y Z para
el mes solicitado, aplica el shock indicado sobre una sola materia prima
manteniendo las demás en su proyección, y devuelve el nuevo costo frente al
de base. Si el endpoint no está disponible, recae en un cálculo local
idéntico sobre los mismos artefactos, de modo que la demostración nunca se
interrumpe.

Entiende expresiones flexibles para el shock ('Y +10%', 'X baja 5%', 'un
aumento del 8% en Z') y para el horizonte ('el próximo mes', 'a 2 meses',
'en 90 días', 'tercer mes').
"""
from __future__ import annotations

import json
import math
import os
import re
import urllib.error
import urllib.request
from pathlib import Path

from src.agent.tools.base_tool import BaseTool
from src.logger import get_logger

logger = get_logger(__name__)

_PCT = re.compile(r"([+-]?\d+(?:[.,]\d+)?)\s*%")
_MATERIAL = re.compile(r"\b(?:price[_\s]*)?([xyz])\b", re.IGNORECASE)
_PALABRAS_BAJA = ("baja", "cae", "disminu", "reduc", "menor", "descen", "recort", "caída", "caida")
_MESES_NUM = re.compile(r"(\d+)\s*mes")        # "a 2 meses"
_MES_ORD = re.compile(r"mes\s+(\d+)")          # "el mes 3"
_DIAS_NUM = re.compile(r"(\d+)\s*d[ií]a")
_MATERIALS = ("Price_X", "Price_Y", "Price_Z")
_EQUIPOS = ("equipo1", "equipo2")

# Endpoint desplegado por defecto; se puede sobreescribir con la variable de
# entorno PREDICT_ENDPOINT o por constructor.
_DEFAULT_ENDPOINT = (
    "https://func-costos-equipos-f8bbhva9gjeea9hk.eastus-01.azurewebsites.net/api/predict"
)

# Mapeo de ordinales en español a número de mes.
_ORDINALES = {
    "primer": 1, "primero": 1, "primera": 1,
    "segundo": 2, "segunda": 2,
    "tercer": 3, "tercero": 3, "tercera": 3,
}


class ScenarioTool(BaseTool):
    name = "simular_escenario"
    description = (
        "Calcula el costo proyectado de los equipos para un horizonte futuro (en "
        "meses o días) y simula shocks de precio. Úsala para '¿cuál será el costo "
        "del Equipo 1 en 2 meses?' o '¿qué pasa con el costo si Y sube 10% el "
        "próximo mes?'. Consulta el endpoint de Azure que encadena el pronóstico "
        "de materias primas con el modelo de costo. Indica el horizonte y, si hay "
        "shock, la materia prima (X, Y o Z) y el porcentaje."
    )

    def __init__(self, models_dir: str | Path, endpoint_url: str | None = None) -> None:
        self._models = Path(models_dir)
        # endpoint_url=None  -> usa env o el endpoint por defecto.
        # endpoint_url=""    -> desactiva el endpoint (solo cálculo local; útil en tests).
        if endpoint_url is None:
            endpoint_url = os.getenv("PREDICT_ENDPOINT", _DEFAULT_ENDPOINT)
        self._endpoint = endpoint_url

    def run(self, query: str) -> str:
        """Interpreta uno o varios escenarios y devuelve el resultado de cada uno.

        Si el usuario plantea varios shocks en el mismo mensaje (por ejemplo
        'X +50% el próximo mes; Y -10% en el mes 3; Z +20%'), los procesa todos
        en una sola invocación, lo que evita múltiples llamadas al modelo.
        """
        scenarios = self._parse_all(query)

        # Varios escenarios: un bloque por cada uno.
        if len(scenarios) >= 2:
            blocks: list[str] = []
            for material, pct, horizon in scenarios:
                data, source = self._predict(horizon, material, pct)
                if data is not None:
                    blocks.append(self._format(data, source))
            if blocks:
                return "\n\n".join(blocks)
            return self._unavailable()

        # Un solo escenario con shock.
        if len(scenarios) == 1:
            material, pct, horizon = scenarios[0]
            data, source = self._predict(horizon, material, pct)
            return self._format(data, source) if data is not None else self._unavailable()

        # Sin shock: pronóstico puro para el horizonte indicado (o el próximo mes).
        horizon = self._parse_horizon(query)
        data, source = self._predict(horizon, None, 0.0)
        return self._format(data, source) if data is not None else self._unavailable()

    @staticmethod
    def _unavailable() -> str:
        return (
            "No se pudo obtener la proyección: ni el endpoint ni los artefactos "
            "locales están disponibles. Ejecute el pipeline o verifique el despliegue."
        )

    def _parse_all(self, query: str) -> list[tuple[str, float, int]]:
        """Extrae todos los escenarios (materia, %, horizonte) del mensaje.

        Divide el texto en cláusulas por signos de puntuación de oración (sin
        romper decimales como '1.5%') y parsea cada una de forma independiente.
        """
        clauses = re.split(r"[?¿!¡;\n]+|\.\s+", query)
        scenarios: list[tuple[str, float, int]] = []
        seen: set[tuple[str, float, int]] = set()
        for clause in clauses:
            shock = self._parse_shock(clause)
            if shock is None:
                continue
            material, pct = shock
            horizon = self._parse_horizon(clause)
            key = (material, pct, horizon)
            if key not in seen:
                seen.add(key)
                scenarios.append(key)
        return scenarios

    # ------------------------------------------------------------------
    # Predicción: endpoint primero, fallback local
    # ------------------------------------------------------------------
    def _predict(
        self, horizon: int, shock_material: str | None, shock_pct: float
    ) -> tuple[dict | None, str]:
        payload = {"horizon_month": horizon}
        if shock_material:
            payload["shock_material"] = shock_material.replace("Price_", "")
            payload["shock_pct"] = shock_pct

        remote = self._call_endpoint(payload)
        if remote is not None:
            return remote, "endpoint"

        local = self._local_predict(horizon, shock_material, shock_pct)
        if local is not None:
            return local, "local"
        return None, "none"

    def _call_endpoint(self, payload: dict) -> dict | None:
        """POST al endpoint de Azure. Devuelve None si falla por cualquier motivo."""
        if not self._endpoint:
            return None
        try:
            body = json.dumps(payload).encode("utf-8")
            req = urllib.request.Request(
                self._endpoint,
                data=body,
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=15) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            if "error" in data:
                logger.warning("Endpoint devolvió error: %s", data["error"])
                return None
            logger.info("Predicción obtenida del endpoint de Azure.")
            return data
        except (urllib.error.URLError, TimeoutError, ValueError, OSError) as exc:
            logger.warning("Endpoint no disponible (%s). Se usa cálculo local.", exc)
            return None

    def _local_predict(
        self, horizon: int, shock_material: str | None, shock_pct: float
    ) -> dict | None:
        """Replica la lógica del endpoint sobre los artefactos locales."""
        weights = self._load(self._models / "relationship_weights.json")
        forecast = self._load(self._models / "forecast_summary.json")
        if weights is None or forecast is None:
            return None

        try:
            n = len(forecast["Price_X"]["mean"])
            requested = int(horizon)
            horizon = max(1, min(requested, n))
            idx = horizon - 1

            baseline = {m: float(forecast[m]["mean"][idx]) for m in _MATERIALS}
            shocked = dict(baseline)
            if shock_material:
                shocked[shock_material] = baseline[shock_material] * (1 + shock_pct / 100.0)

            result: dict = {
                "mode": "scenario" if shock_material else "forecast",
                "horizon_month": horizon,
                "horizon_date": forecast["Price_X"]["dates"][idx],
                "horizon_clamped": requested != horizon,
                "max_horizon_month": n,
                "materials": {
                    m: {
                        "baseline": round(baseline[m], 2),
                        "value": round(shocked[m], 2),
                        "shocked": bool(shock_material == m),
                    }
                    for m in _MATERIALS
                },
            }
            if shock_material:
                result["shock"] = {
                    "material": shock_material.replace("Price_", ""),
                    "pct": round(shock_pct, 2),
                }

            for eq_key in _EQUIPOS:
                base_mean = float(forecast[eq_key]["mean"][idx])
                base_lower = float(forecast[eq_key]["lower"][idx])
                base_upper = float(forecast[eq_key]["upper"][idx])
                if shock_material:
                    delta = self._cost(weights[eq_key], shocked) - self._cost(
                        weights[eq_key], baseline
                    )
                    delta_pct = (delta / base_mean * 100.0) if base_mean else 0.0
                    result[eq_key] = {
                        "mean": round(base_mean + delta, 2),
                        "lower": round(base_lower + delta, 2),
                        "upper": round(base_upper + delta, 2),
                        "baseline_mean": round(base_mean, 2),
                        "delta": round(delta, 2),
                        "delta_pct": round(delta_pct, 2),
                    }
                else:
                    result[eq_key] = {
                        "mean": round(base_mean, 2),
                        "lower": round(base_lower, 2),
                        "upper": round(base_upper, 2),
                        "baseline_mean": round(base_mean, 2),
                        "delta": 0.0,
                        "delta_pct": 0.0,
                    }
            return result
        except (KeyError, IndexError, TypeError) as exc:
            logger.warning("Fallo en el cálculo local: %s", exc)
            return None

    # ------------------------------------------------------------------
    # Formato de salida para el modelo de lenguaje
    # ------------------------------------------------------------------
    @staticmethod
    def _format(data: dict, source: str) -> str:
        fuente = (
            "endpoint de Azure (func-costos-equipos)"
            if source == "endpoint"
            else "cálculo local sobre los artefactos del modelo (endpoint no disponible)"
        )
        mes = data["horizon_month"]
        fecha = data.get("horizon_date", "")[:7]
        es_shock = data.get("mode") == "scenario"

        lines: list[str] = []
        if es_shock:
            sh = data["shock"]
            signo = "+" if sh["pct"] >= 0 else ""
            lines.append(
                f"=== Escenario: {sh['material']} {signo}{sh['pct']:.0f}% "
                f"en el mes {mes} ({fecha}) ==="
            )
        else:
            lines.append(f"=== Costo proyectado para el mes {mes} ({fecha}) ===")

        if data.get("horizon_clamped"):
            lines.append(
                f"(El pronóstico cubre {data['max_horizon_month']} meses; se usó el "
                f"último mes disponible.)"
            )

        lines.append("")
        lines.append("Precios de materias primas proyectados para el mes:")
        for mat in _MATERIALS:
            blk = data["materials"][mat]
            nombre = mat.replace("Price_", "")
            if blk["shocked"]:
                lines.append(
                    f"  {nombre}: {blk['baseline']:.2f} -> {blk['value']:.2f} (con shock)"
                )
            else:
                lines.append(f"  {nombre}: {blk['value']:.2f} (proyección)")

        lines.append("")
        for eq_key in _EQUIPOS:
            eq = data[eq_key]
            label = eq_key.replace("equipo", "Equipo ")
            if es_shock:
                lines.append(
                    f"{label}: {eq['baseline_mean']:.2f} -> {eq['mean']:.2f}  "
                    f"(cambio {eq['delta']:+.2f}, {eq['delta_pct']:+.1f}%)  "
                    f"IC 90% [{eq['lower']:.2f} - {eq['upper']:.2f}]"
                )
            else:
                lines.append(
                    f"{label}: {eq['mean']:.2f}  "
                    f"IC 90% [{eq['lower']:.2f} - {eq['upper']:.2f}]"
                )

        lines.append("")
        if es_shock:
            lines.append(
                "El costo combina la proyección de las tres materias primas para el "
                "mes (etapa 1) con el modelo estructural OLS (etapa 2); el shock solo "
                "altera la materia prima indicada y desplaza el intervalo del pronóstico."
            )
        lines.append(f"Fuente: {fuente}.")
        return "\n".join(lines)

    # ------------------------------------------------------------------
    # Parsing
    # ------------------------------------------------------------------
    @staticmethod
    def _parse_shock(query: str) -> tuple[str, float] | None:
        mat_match = _MATERIAL.search(query)
        pct_match = _PCT.search(query)
        if mat_match is None or pct_match is None:
            return None

        material = f"Price_{mat_match.group(1).upper()}"
        raw = pct_match.group(1).replace(",", ".")
        pct = float(raw)
        if not raw.startswith(("+", "-")):
            if any(w in query.lower() for w in _PALABRAS_BAJA):
                pct = -pct
        return material, pct

    @staticmethod
    def _parse_horizon(query: str) -> int:
        """Extrae el mes objetivo (1..N). Por defecto 1 (el próximo mes)."""
        low = query.lower()

        # "el próximo mes" / "el siguiente mes" / "mes que viene"
        if any(w in low for w in ("próximo mes", "proximo mes", "siguiente mes", "mes que viene", "mes entrante")):
            return 1

        # Ordinales: "primer mes", "segundo mes", "tercer mes"
        for palabra, num in _ORDINALES.items():
            if re.search(rf"\b{palabra}\s+mes", low):
                return num

        # "el mes 3" (número después de 'mes')
        mo = _MES_ORD.search(low)
        if mo:
            return max(1, int(mo.group(1)))

        # "a N meses" / "en N meses" / "N meses" (número antes de 'mes')
        m = _MESES_NUM.search(low)
        if m:
            return max(1, int(m.group(1)))

        # "en N días" -> redondea hacia arriba a meses (~30 días)
        d = _DIAS_NUM.search(low)
        if d:
            return max(1, math.ceil(int(d.group(1)) / 30))

        return 1

    @staticmethod
    def _cost(eq: dict, prices: dict) -> float:
        coef = eq["coef"]
        intercept = float(eq.get("intercept", 0.0))
        return (
            intercept
            + coef["Price_X"] * prices["Price_X"]
            + coef["Price_Y"] * prices["Price_Y"]
            + coef["Price_Z"] * prices["Price_Z"]
        )

    @staticmethod
    def _load(path: Path) -> dict | None:
        if not path.exists():
            return None
        return json.loads(path.read_text(encoding="utf-8"))
