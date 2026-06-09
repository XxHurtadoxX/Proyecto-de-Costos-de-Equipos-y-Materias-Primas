"""Experimento de curvatura: VECM vs VAR de memoria extendida vs VAR base.

Motivacion de negocio: el pronostico mensual admite estabilidad (tres meses de
poco movimiento es razonable para planeacion presupuestal), pero el pronostico
diario debe mostrar dinamica; una linea plana no sirve para leer el corto plazo.
El VAR en diferencias pierde memoria rapido (el AIC elige ordenes bajos y el
pronostico converge al drift tras uno o dos pasos), lo que produce esa planitud.

Hipotesis: para un sistema de materias primas cointegrado, el termino de
correccion de error del VECM introduce una fuerza que atrae cada serie a su
equilibrio de largo plazo, generando curvatura estructural en el horizonte. Se
contrasta tambien un VAR con memoria extendida (max_lags=6, seleccion por BIC)
por si una ventana mas larga basta para recuperar dinamica sin VECM.

Paso previo obligado: prueba de cointegracion de Johansen. Si el rango es cero,
no hay relacion de equilibrio y el VECM no se justifica.

Se mide sobre el sistema mensual (horizonte 3) y sobre el diario (horizonte 22),
con backtest de origen movil y las mismas metricas probabilisticas del resto del
proyecto: MASE, CRPS, Winkler, MAPE, cobertura y, en el centro de este
experimento, la Planitud (cambio relativo de la media sobre el horizonte).
"""
from __future__ import annotations

import json
import time
import warnings
import logging
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

warnings.filterwarnings("ignore")
logging.disable(logging.CRITICAL)

import sys
HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent.parent))
from harness import rolling_origin_eval
import models_zoo as Z

ROOT = Path(__file__).parent.parent.parent
RESULTS = Path(__file__).parent / "results"
RESULTS.mkdir(exist_ok=True)

MATERIALS = ["Price_X", "Price_Y", "Price_Z"]


def _avg_rows(accum):
    return {
        "MASE": float(np.mean([a.mase for a in accum])),
        "CRPS": float(np.mean([a.crps for a in accum])),
        "Winkler": float(np.mean([a.winkler for a in accum])),
        "MAPE": float(np.mean([a.mape for a in accum])),
        "Cobertura90": float(np.mean([a.coverage for a in accum])),
        "Planitud": float(np.mean([a.flatness for a in accum])),
        "origenes_tot": int(sum(a.n_origins for a in accum)),
    }


# ───────────────────────────── Mensual ───────────────────────────────────────
def _candidates_monthly(frame, col):
    return {
        "VAR (AIC, lag<=3)": Z.make_var(frame[col], frame, col),
        "VAR-BIC (lag<=6)": Z.make_var_bic(frame[col], frame, col, max_lags=6),
        "VECM (Johansen)": Z.make_vecm(frame[col], frame, col),
    }


def _eval_monthly(frame, col, name, min_trains, horizon):
    pf = _candidates_monthly(frame, col)[name]
    accum = [rolling_origin_eval(frame[col], pf, horizon=horizon, min_train=mt)
             for mt in min_trains]
    return col, name, _avg_rows(accum)


# ────────────────────────────── Diario ───────────────────────────────────────
def _candidates_daily(frame, col):
    # n_sim reducido: el backtest diario tiene muchos mas origenes que el mensual.
    return {
        "VAR (AIC, lag<=3)": Z.make_var(frame[col], frame, col, n_sim=2000),
        "VAR-BIC (lag<=6)": Z.make_var_bic(frame[col], frame, col, max_lags=6, n_sim=2000),
        "VECM (Johansen)": Z.make_vecm(frame[col], frame, col),
    }


def _eval_daily(frame, col, name, min_trains, horizon, step):
    pf = _candidates_daily(frame, col)[name]
    accum = [rolling_origin_eval(frame[col], pf, horizon=horizon, min_train=mt, step=step)
             for mt in min_trains]
    return col, name, _avg_rows(accum)


def _print_table(table, materials):
    for col in materials:
        df = pd.DataFrame(table[col]).T
        print(f"===== {col} =====")
        print(df.round(3).to_string())
        print()


def _decide(table, materials):
    """Elige, por materia, el modelo con mejor MASE entre los que NO son planos
    (Planitud >= 0.010), desempatando por CRPS. Si ninguno supera el umbral de
    planitud, toma el de mayor Planitud."""
    FLAT_EPS = 0.010
    decision = {}
    for col in materials:
        elegibles = {n: a for n, a in table[col].items() if a["Planitud"] >= FLAT_EPS}
        if elegibles:
            ganador = min(elegibles.items(), key=lambda kv: (kv[1]["MASE"], kv[1]["CRPS"]))
        else:
            ganador = max(table[col].items(), key=lambda kv: kv[1]["Planitud"])
        decision[col] = ganador[0]
    return decision


def main():
    monthly = pd.read_csv(
        ROOT / "data/processed/series_mensuales.csv", parse_dates=["Date"], index_col="Date"
    ).asfreq("MS")[MATERIALS]
    daily = pd.read_csv(
        ROOT / "data/processed/series_diarias.csv", parse_dates=["Date"], index_col="Date"
    ).asfreq("B").ffill()[MATERIALS]

    # ── Johansen (paso previo obligado) ──────────────────────────────────────
    print("########## Prueba de cointegracion de Johansen ##########\n")
    joh_m = Z.johansen_report(monthly)
    joh_d = Z.johansen_report(daily)
    print(f"Sistema MENSUAL  -> rango de cointegracion al 5%: {joh_m['rango_seleccionado_5pct']}")
    print(pd.DataFrame(joh_m["traza"]).round(2).to_string(index=False))
    print(f"\nSistema DIARIO   -> rango de cointegracion al 5%: {joh_d['rango_seleccionado_5pct']}")
    print(pd.DataFrame(joh_d["traza"]).round(2).to_string(index=False))
    print()

    names = list(_candidates_monthly(monthly, MATERIALS[0]).keys())

    # ── Mensual: horizonte 3, muchos origenes ────────────────────────────────
    print("\n########## MENSUAL (horizonte 3) ##########\n")
    MT_M = [72, 80, 88, 96]
    t0 = time.time()
    out_m = Parallel(n_jobs=8, prefer="processes")(
        delayed(_eval_monthly)(monthly, col, name, MT_M, 3)
        for col in MATERIALS for name in names
    )
    print(f"Evaluado en {time.time()-t0:.0f}s\n")
    table_m = {col: {n: avg for c, n, avg in out_m if c == col} for col in MATERIALS}
    _print_table(table_m, MATERIALS)
    dec_m = _decide(table_m, MATERIALS)
    print("Decision mensual:", dec_m, "\n")

    # ── Diario: horizonte 22, step 21 para acotar el costo ───────────────────
    print("\n########## DIARIO (horizonte 22 dias habiles) ##########\n")
    MT_D = [756, 1260, 1764, 2268]   # ~3, 5, 7, 9 anios de dias habiles
    STEP_D = 21
    t0 = time.time()
    out_d = Parallel(n_jobs=8, prefer="processes")(
        delayed(_eval_daily)(daily, col, name, MT_D, 22, STEP_D)
        for col in MATERIALS for name in names
    )
    print(f"Evaluado en {time.time()-t0:.0f}s\n")
    table_d = {col: {n: avg for c, n, avg in out_d if c == col} for col in MATERIALS}
    _print_table(table_d, MATERIALS)
    dec_d = _decide(table_d, MATERIALS)
    print("Decision diaria:", dec_d, "\n")

    payload = {
        "johansen": {"mensual": joh_m, "diario": joh_d},
        "mensual": {"tabla": table_m, "decision": dec_m},
        "diario": {"tabla": table_d, "decision": dec_d},
    }
    (RESULTS / "vecm.json").write_text(
        json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    print("Guardado:", RESULTS / "vecm.json")


if __name__ == "__main__":
    main()
