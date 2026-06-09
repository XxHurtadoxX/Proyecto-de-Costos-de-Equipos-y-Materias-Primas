"""Evaluacion anidada (out-of-sample) honesta para los modelos de ML.

Corrige el sesgo de seleccion de la busqueda original, donde los hiperparametros
se afinaban y se reportaban sobre los mismos origenes moviles. Aqui la linea de
tiempo se parte en dos bloques que no se solapan en la SELECCION:

  - Ventana de TUNING (origenes tempranos): se eligen los hiperparametros del ML
    por MAPE, sin mirar el periodo de prueba.
  - Ventana de TEST (origenes tardios, intocados en el tuning): se evalua la
    configuracion ya congelada, con intervalos por prediccion conforme. Ese
    numero es el desempeno honesto del ML.

Para que la comparacion sea limpia, el VECM de produccion y el ARIMA-log clasico
se evaluan sobre EXACTAMENTE los mismos origenes de test. El VECM no tiene sesgo
porque su orden (BIC/AIC) y su rango (Johansen) son in-sample y no miran el test.

La pregunta que responde: medido sin sesgo en una ventana intocada, ¿algun ML
supera al VECM? Si no, la eleccion del VECM se sostiene con rigor de ML.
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
ROOT = HERE.parent.parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ROOT))
from harness import rolling_origin_eval
import models_zoo as Z

RESULTS = HERE / "results"
RESULTS.mkdir(exist_ok=True)

MATERIALS = ["Price_X", "Price_Y", "Price_Z"]
HORIZON = 3

# Particion temporal de origenes (la serie mensual tiene 164 meses).
TUNE_MIN = 72        # primer origen de tuning
TUNE_MAX = 120       # exclusivo: tuning usa origenes [72, 120)  -> ~48 origenes
TEST_MIN = 120       # test usa origenes [120, fin)              -> ~41 origenes

N_CONFIGS = 60

LGB_GRID = {
    "num_leaves": [7, 15, 31, 63], "max_depth": [2, 3, 4, 6, -1],
    "learning_rate": [0.01, 0.02, 0.05, 0.1], "n_estimators": [150, 300, 600, 1000],
    "min_child_samples": [3, 5, 10, 20], "subsample": [0.7, 0.8, 0.9, 1.0],
    "colsample_bytree": [0.7, 0.8, 0.9, 1.0], "reg_alpha": [0.0, 0.1, 0.5, 1.0],
    "reg_lambda": [0.0, 0.1, 0.5, 1.0],
}
XGB_GRID = {
    "max_depth": [2, 3, 4, 6], "learning_rate": [0.01, 0.02, 0.05, 0.1],
    "n_estimators": [150, 300, 600, 1000], "min_child_weight": [1, 3, 5, 10],
    "subsample": [0.7, 0.8, 0.9, 1.0], "colsample_bytree": [0.7, 0.8, 0.9, 1.0],
    "reg_alpha": [0.0, 0.1, 0.5, 1.0], "reg_lambda": [0.0, 0.5, 1.0, 2.0],
    "gamma": [0.0, 0.1, 0.5],
}

FAMILIES = [
    ("lightgbm", False, "LGB-uni"),
    ("lightgbm", True, "LGB-MV"),
    ("xgboost", False, "XGB-uni"),
    ("xgboost", True, "XGB-MV"),
]


def sample_configs(grid, n, seed, fixed):
    rng = np.random.default_rng(seed)
    seen, out = set(), []
    while len(out) < n and len(seen) < 5000:
        cfg = {k: rng.choice(v).item() for k, v in grid.items()}
        key = tuple(sorted(cfg.items()))
        if key in seen:
            continue
        seen.add(key)
        cfg = dict(cfg); cfg.update(fixed)
        out.append(cfg)
    return out


def _tune_mape(monthly, col, backend, mv, params):
    """MAPE puntual de una config SOLO en la ventana de tuning [TUNE_MIN, TUNE_MAX)."""
    import warnings as _w
    _w.filterwarnings("ignore")
    frame = monthly if mv else None
    target = col if mv else None
    pf = Z.make_boost_point(monthly[col], frame, target, backend=backend, params=params)
    r = rolling_origin_eval(monthly[col], pf, horizon=HORIZON,
                            min_train=TUNE_MIN, max_origin=TUNE_MAX)
    return r.mape


def tune_family(monthly, col, backend, mv, seed):
    grid = LGB_GRID if backend == "lightgbm" else XGB_GRID
    fixed = {"num_threads": 1} if backend == "lightgbm" else {"n_jobs": 1}
    configs = sample_configs(grid, N_CONFIGS, seed, fixed)
    mapes = Parallel(n_jobs=11, prefer="processes")(
        delayed(_tune_mape)(monthly, col, backend, mv, c) for c in configs
    )
    ranked = sorted(zip(mapes, configs), key=lambda t: (np.inf if np.isnan(t[0]) else t[0]))
    return ranked[0]  # (mejor_mape_tuning, mejor_config)


def _row(fr):
    return {"MAPE": round(fr.mape, 3), "MASE": round(fr.mase, 4),
            "CRPS": round(fr.crps, 3), "Winkler": round(fr.winkler, 3),
            "Cobertura90": round(fr.coverage, 3), "Planitud": round(fr.flatness, 4),
            "origenes": fr.n_origins}


def eval_on_test(monthly, col, pf):
    fr = rolling_origin_eval(monthly[col], pf, horizon=HORIZON, min_train=TEST_MIN)
    return _row(fr)


def main():
    monthly = pd.read_csv(
        ROOT / "data/processed/series_mensuales.csv", parse_dates=["Date"], index_col="Date"
    ).asfreq("MS")[MATERIALS]
    n = len(monthly)
    print(f"Serie: {n} meses.  Tuning: origenes [{TUNE_MIN},{TUNE_MAX})  "
          f"Test: origenes [{TEST_MIN},{n})\n")

    out = {}
    for col in MATERIALS:
        print(f"===== {col} =====")
        tabla = {}

        # --- Referencias clasicas en la ventana de TEST (sin sesgo) -----------
        tabla["VECM (produccion)"] = eval_on_test(monthly, col, Z.make_vecm(monthly[col], monthly, col))
        tabla["ARIMA-log"] = eval_on_test(monthly, col, Z.make_sarima(monthly[col]))

        # --- ML: tuning en ventana temprana, test en ventana tardia -----------
        for seed, (backend, mv, label) in enumerate(FAMILIES):
            t = time.time()
            best_mape_tune, best_cfg = tune_family(monthly, col, backend, mv, seed=200 + seed)
            clean = {k: v for k, v in best_cfg.items() if k not in ("num_threads", "n_jobs")}
            frame = monthly if mv else None
            target = col if mv else None
            # Config congelada + intervalos conformes, evaluada en TEST
            pf = Z.make_boost_conformal(monthly[col], frame, target,
                                        backend=backend, params=dict(best_cfg))
            row = eval_on_test(monthly, col, pf)
            row["MAPE_tuning"] = round(float(best_mape_tune), 3)
            row["best_params"] = clean
            tabla[label] = row
            print(f"  {label:8} tuning MAPE={best_mape_tune:6.3f}%  ->  "
                  f"test MAPE={row['MAPE']:6.3f}% MASE={row['MASE']:.3f} "
                  f"CRPS={row['CRPS']:.2f} Cob={row['Cobertura90']:.2f}  ({time.time()-t:.0f}s)")

        # --- Decision en la ventana de TEST -----------------------------------
        # mismo criterio de produccion: mejor MASE entre los no planos, desempata CRPS
        cand = {k: v for k, v in tabla.items() if v.get("Planitud", 1) >= 0.005}
        if not cand:
            cand = tabla
        ganador = min(cand.items(), key=lambda kv: (kv[1]["MASE"], kv[1]["CRPS"]))
        out[col] = {"tabla": tabla, "ganador_test": ganador[0]}
        df = pd.DataFrame({k: {m: v.get(m) for m in
                               ["MAPE", "MASE", "CRPS", "Winkler", "Cobertura90", "Planitud"]}
                           for k, v in tabla.items()}).T
        print(df.to_string())
        print(f"  -> ganador en TEST (MASE, desempata CRPS): {ganador[0]}\n")

    (RESULTS / "ml_nested.json").write_text(
        json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    print("Guardado:", RESULTS / "ml_nested.json")
    print("\nResumen ganador por serie en la ventana de TEST intocada:")
    for col in MATERIALS:
        print(f"  {col}: {out[col]['ganador_test']}")


if __name__ == "__main__":
    main()
