"""Seleccion de modelos NO planos con metricas de pronostico probabilistico.

Motivacion: el ARIMA(p,1,q) sin deriva colapsa en un paseo aleatorio y produce
un pronostico plano que el negocio no quiere. Aqui se evalua un abanico de
modelos con dinamica propia (deriva, tendencia amortiguada, reversion a la media
y el VAR multivariado) con metricas que van mas alla del MAPE:

  - MASE: error escalado contra el paseo aleatorio (delata la planitud).
  - Winkler / Interval Score y CRPS: scores propios del intervalo y de la
    distribucion (Gneiting & Raftery 2007; Hyndman & Athanasopoulos).
  - Planitud: cambio relativo de la media sobre el horizonte.

Se promedia sobre muchos origenes (step=1) y varios min_train para que la
comparacion sea significativa y no dependa del corte. La regla de seleccion
excluye los pronosticos casi planos (salvo el multivariado, que es no plano por
construccion) y, entre los que si tienen dinamica, elige el de mejor MASE,
desempatando por Winkler.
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
sys.path.insert(0, str(HERE))            # importar harness/models_zoo
sys.path.insert(0, str(HERE.parent.parent))  # importar el paquete src
from harness import rolling_origin_eval
import models_zoo as Z

ROOT = Path(__file__).parent.parent.parent
RESULTS = Path(__file__).parent / "results"
RESULTS.mkdir(exist_ok=True)

MATERIALS = ["Price_X", "Price_Y", "Price_Z"]
MIN_TRAINS = [72, 80, 88, 96]   # muchos origenes (92, 84, 76, 68) para significancia
FLAT_EPS = 0.010                # planitud minima para considerar "no plano"


def candidates(monthly, col):
    return {
        "ARIMA-log (RW)": Z.make_sarima(monthly[col]),
        "ARIMA+drift": Z.make_arima_drift(monthly[col]),
        "ETS-damped": Z.make_ets_damped(monthly[col]),
        "AR-niveles(MR)": Z.make_ar_levels(monthly[col]),
        "Theta": Z.make_theta(monthly[col]),
        "VAR": Z.make_var(monthly[col], monthly, col),
    }


def eval_one(monthly, col, name, mk_key):
    # reconstruye el predict_fn dentro del worker (no se puede picklear el closure)
    pf = candidates(monthly, col)[name]
    accum = []
    for mt in MIN_TRAINS:
        r = rolling_origin_eval(monthly[col], pf, horizon=3, min_train=mt)
        accum.append(r)
    # promedio sobre min_trains
    avg = {
        "MASE": float(np.mean([a.mase for a in accum])),
        "CRPS": float(np.mean([a.crps for a in accum])),
        "Winkler": float(np.mean([a.winkler for a in accum])),
        "MAPE": float(np.mean([a.mape for a in accum])),
        "Cobertura90": float(np.mean([a.coverage for a in accum])),
        "Planitud": float(np.mean([a.flatness for a in accum])),
        "origenes_tot": int(sum(a.n_origins for a in accum)),
    }
    return col, name, avg


def main():
    monthly = pd.read_csv(
        ROOT / "data/processed/series_mensuales.csv", parse_dates=["Date"], index_col="Date"
    ).asfreq("MS")

    names = list(candidates(monthly, MATERIALS[0]).keys())
    tasks = [(col, name) for col in MATERIALS for name in names]
    t0 = time.time()
    out_list = Parallel(n_jobs=8, prefer="processes")(
        delayed(eval_one)(monthly, col, name, name) for col, name in tasks
    )
    print(f"Evaluado en {time.time()-t0:.0f}s sobre {MIN_TRAINS} min_train\n")

    table, decision = {}, {}
    for col in MATERIALS:
        table[col] = {name: avg for c, name, avg in out_list if c == col}
        df = pd.DataFrame(table[col]).T
        print(f"===== {col} =====")
        print(df.round(3).to_string())

        # Regla: no planos (Planitud>=eps) o multivariado; mejor MASE, desempata Winkler.
        elegibles = {
            n: a for n, a in table[col].items()
            if a["Planitud"] >= FLAT_EPS or n == "VAR"
        }
        if not elegibles:
            elegibles = table[col]
        ganador = min(elegibles.items(), key=lambda kv: (kv[1]["MASE"], kv[1]["Winkler"]))
        decision[col] = ganador[0]
        rw = "RW(plano)" if table[col]["ARIMA-log (RW)"]["Planitud"] < FLAT_EPS else "no plano"
        print(f"  -> elegido: {ganador[0]}   (baseline ARIMA-log es {rw})\n")

    (RESULTS / "nonrw.json").write_text(
        json.dumps({"table": table, "decision": decision}, indent=2, ensure_ascii=False),
        encoding="utf-8")
    print("Decision por materia:", decision)
    print("Guardado:", RESULTS / "nonrw.json")


if __name__ == "__main__":
    main()
