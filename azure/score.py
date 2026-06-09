"""Lógica de inferencia para el endpoint de Azure Functions.

El endpoint expone la arquitectura de dos etapas del proyecto:

  Etapa 1 (pronóstico de insumos)  -->  Etapa 2 (modelo de costo)
  sistema VECM cointegrado              relación estructural OLS

Es decir, primero se proyectan los precios de las materias primas X, Y, Z
hacia el horizonte solicitado (artefacto forecast_summary.json, generado por
el pipeline local con el sistema VECM) y luego esos precios proyectados
alimentan los pesos estructurales OLS (relationship_weights.json) para obtener
el costo de cada equipo. Esto permite responder preguntas del tipo:

  - "¿cuál será el costo del Equipo 1 dentro de 2 meses?"  (modo forecast)
  - "¿y si X sufre un shock de +50% el próximo mes?"        (modo scenario)

Modos de la petición (POST JSON):

  1. forecast   { "horizon_month": 2 }
  2. scenario   { "horizon_month": 1, "shock_material": "X", "shock_pct": 50 }
  3. spot       { "Price_X": 86, "Price_Y": 554, "Price_Z": 2120 }

Puede probarse localmente sin Azure con:
    python azure/score.py --local

En Azure Functions, el runtime importa 'main' como el handler de la función.
"""
from __future__ import annotations

import json
import logging
import os
from pathlib import Path

import numpy as np

logger = logging.getLogger(__name__)

ROOT = Path(__file__).parent.parent
MODELS_DIR = Path(os.getenv("MODELS_DIR", str(ROOT / "models")))

_MATERIALS = ("Price_X", "Price_Y", "Price_Z")
_EQUIPOS = ("equipo1", "equipo2")

_WEIGHTS: dict | None = None
_FORECAST: dict | None = None


def _load_artifacts() -> tuple[dict, dict]:
    """Carga los artefactos en memoria la primera vez que se invoca el endpoint."""
    global _WEIGHTS, _FORECAST

    if _WEIGHTS is None:
        weights_path = MODELS_DIR / "relationship_weights.json"
        if not weights_path.exists():
            raise FileNotFoundError(
                f"Artefacto de pesos no encontrado en {weights_path}. "
                "Ejecute el pipeline local antes de desplegar."
            )
        _WEIGHTS = json.loads(weights_path.read_text(encoding="utf-8"))
        logger.info("Pesos estructurales cargados.")

    if _FORECAST is None:
        fc_path = MODELS_DIR / "forecast_summary.json"
        if not fc_path.exists():
            raise FileNotFoundError(
                f"Artefacto de pronóstico no encontrado en {fc_path}. "
                "Ejecute el pipeline local antes de desplegar."
            )
        _FORECAST = json.loads(fc_path.read_text(encoding="utf-8"))
        logger.info("Pronóstico precalculado cargado.")

    return _WEIGHTS, _FORECAST


def _cost_from_prices(weights: dict, eq_key: str, prices: dict) -> float:
    """Aplica los pesos estructurales OLS a un vector de precios."""
    eq = weights[eq_key]
    coef = eq["coef"]
    intercept = float(eq.get("intercept", 0.0))
    return (
        intercept
        + coef["Price_X"] * prices["Price_X"]
        + coef["Price_Y"] * prices["Price_Y"]
        + coef["Price_Z"] * prices["Price_Z"]
    )


def normalize_material(raw: str | None) -> str | None:
    """Normaliza 'x', 'X', 'price_x' -> 'Price_X'. Devuelve None si no aplica."""
    if not raw:
        return None
    letter = raw.strip().upper().replace("PRICE_", "").replace("PRICE", "")
    if letter in ("X", "Y", "Z"):
        return f"Price_{letter}"
    return None


def _horizon_count(forecast: dict) -> int:
    """Número de meses disponibles en el pronóstico (típicamente 3)."""
    return len(forecast["Price_X"]["mean"])


def predict_horizon(
    horizon_month: int = 1,
    shock_material: str | None = None,
    shock_pct: float = 0.0,
) -> dict:
    """Costo de los equipos en un mes futuro, con shock opcional de una materia prima.

    Toma los precios proyectados de X, Y, Z para el mes solicitado (etapa 1),
    aplica el shock indicado sobre una sola materia prima manteniendo las demás
    en su proyección, y evalúa el modelo estructural OLS (etapa 2). El intervalo
    del pronóstico se desplaza por el efecto determinista del shock.

    Args:
        horizon_month: Mes objetivo (1 = primer mes proyectado, hasta el máximo).
        shock_material: 'Price_X' | 'Price_Y' | 'Price_Z' o None para forecast puro.
        shock_pct: Variación porcentual del shock (ej. 50 para +50%, -10 para -10%).

    Returns:
        Diccionario con el horizonte, los precios de insumos usados y el costo de
        cada equipo (media e intervalo), incluyendo el delta del shock si aplica.
    """
    weights, forecast = _load_artifacts()

    n = _horizon_count(forecast)
    requested = int(horizon_month)
    horizon_month = max(1, min(requested, n))
    clamped = requested != horizon_month
    idx = horizon_month - 1

    material = normalize_material(shock_material)
    pct = float(shock_pct) if material else 0.0

    # Etapa 1: precios proyectados de cada insumo para el mes objetivo
    baseline = {mat: float(forecast[mat]["mean"][idx]) for mat in _MATERIALS}
    shocked = dict(baseline)
    if material:
        shocked[material] = baseline[material] * (1 + pct / 100.0)

    materials_block = {
        mat: {
            "baseline": round(baseline[mat], 2),
            "value": round(shocked[mat], 2),
            "shocked": bool(material == mat),
        }
        for mat in _MATERIALS
    }

    result: dict = {
        "mode": "scenario" if material else "forecast",
        "horizon_month": horizon_month,
        "horizon_date": forecast["Price_X"]["dates"][idx],
        "horizon_clamped": clamped,
        "max_horizon_month": n,
        "materials": materials_block,
    }
    if material:
        result["shock"] = {
            "material": material.replace("Price_", ""),
            "pct": round(pct, 2),
        }

    # Etapa 2: modelo estructural sobre los precios proyectados (con/sin shock)
    for eq_key in _EQUIPOS:
        base_mean = float(forecast[eq_key]["mean"][idx])
        base_lower = float(forecast[eq_key]["lower"][idx])
        base_upper = float(forecast[eq_key]["upper"][idx])

        if material:
            # Efecto determinista del shock vía pesos OLS, anclado en la media MC
            struct_base = _cost_from_prices(weights, eq_key, baseline)
            struct_shock = _cost_from_prices(weights, eq_key, shocked)
            delta = struct_shock - struct_base
            mean = base_mean + delta
            lower = base_lower + delta
            upper = base_upper + delta
            delta_pct = (delta / base_mean * 100.0) if base_mean else 0.0
            result[eq_key] = {
                "mean": round(mean, 2),
                "lower": round(lower, 2),
                "upper": round(upper, 2),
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


def predict(
    price_x: float,
    price_y: float,
    price_z: float,
    confidence_level: float = 0.90,
    n_simulations: int = 5000,
) -> dict:
    """Costo estructural de cada equipo para precios spot explícitos.

    Aplica los pesos OLS a los precios recibidos y cuantifica la incertidumbre
    estructural (error residual) por simulación Monte Carlo usando el MAPE de
    reconstrucción como proxy de la desviación estándar.
    """
    weights, _ = _load_artifacts()
    alpha_half = (1 - confidence_level) / 2
    rng = np.random.default_rng()
    z = float(np.quantile(rng.standard_normal(20_000), 1 - alpha_half))  # ≈1.645

    prices = {"Price_X": price_x, "Price_Y": price_y, "Price_Z": price_z}
    result: dict[str, dict] = {}

    for eq_key in _EQUIPOS:
        eq = weights[eq_key]
        mape_rec = float(eq["mape_reconstruction"]) / 100.0
        point = _cost_from_prices(weights, eq_key, prices)

        noise_std = abs(point) * mape_rec / max(z, 1e-6)
        samples = rng.normal(point, noise_std, n_simulations)

        result[eq_key] = {
            "mean": round(float(point), 2),
            "lower": round(float(np.quantile(samples, alpha_half)), 2),
            "upper": round(float(np.quantile(samples, 1 - alpha_half)), 2),
            "confidence_level": confidence_level,
        }

    return result


def handle_request(body: dict) -> dict:
    """Despacha la petición al modo correcto según los campos presentes."""
    if "horizon_month" in body or "shock_material" in body or "shock_pct" in body:
        return predict_horizon(
            horizon_month=int(body.get("horizon_month", 1)),
            shock_material=body.get("shock_material"),
            shock_pct=float(body.get("shock_pct", 0.0)),
        )

    required = _MATERIALS
    missing = [k for k in required if k not in body]
    if missing:
        raise ValueError(
            f"Petición inválida. Use horizon_month (+ shock opcional) o "
            f"los tres precios spot. Campos ausentes: {missing}"
        )
    return predict(
        price_x=float(body["Price_X"]),
        price_y=float(body["Price_Y"]),
        price_z=float(body["Price_Z"]),
        confidence_level=float(body.get("confidence_level", 0.90)),
    )


# ── Handler de Azure Functions ───────────────────────────────────────────────

try:
    import azure.functions as func

    app = func.FunctionApp(http_auth_level=func.AuthLevel.ANONYMOUS)

    @app.route(route="predict", methods=["POST"])
    def main(req: func.HttpRequest) -> func.HttpResponse:
        """Endpoint principal. Acepta horizonte/shock o precios spot."""
        try:
            body = req.get_json()
        except ValueError:
            return func.HttpResponse(
                json.dumps({"error": "Body JSON inválido."}),
                status_code=400,
                mimetype="application/json",
            )

        try:
            output = handle_request(body)
            return func.HttpResponse(
                json.dumps(output, ensure_ascii=False),
                status_code=200,
                mimetype="application/json",
            )
        except ValueError as exc:
            return func.HttpResponse(
                json.dumps({"error": str(exc)}),
                status_code=422,
                mimetype="application/json",
            )
        except Exception as exc:
            logger.error("Error en predict: %s", exc)
            return func.HttpResponse(
                json.dumps({"error": str(exc)}),
                status_code=500,
                mimetype="application/json",
            )

except ImportError:
    pass  # azure.functions no está instalado en local; se usa VS Code para desplegar.


# ── Prueba local ─────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Prueba local del scoring script.")
    parser.add_argument("--local", action="store_true")
    parser.add_argument("--horizon", type=int, default=None, help="Mes objetivo (1-3).")
    parser.add_argument("--shock-material", type=str, default=None, help="X, Y o Z.")
    parser.add_argument("--shock-pct", type=float, default=0.0)
    parser.add_argument("--x", type=float, default=86.0)
    parser.add_argument("--y", type=float, default=554.0)
    parser.add_argument("--z", type=float, default=2120.0)
    args = parser.parse_args()

    if args.local:
        if args.horizon is not None or args.shock_material:
            out = predict_horizon(
                horizon_month=args.horizon or 1,
                shock_material=args.shock_material,
                shock_pct=args.shock_pct,
            )
        else:
            out = predict(args.x, args.y, args.z)
        print(json.dumps(out, indent=2, ensure_ascii=False))
    else:
        parser.print_help()
