"""Busqueda aleatoria de hiperparametros para los modelos de ML.

Para cada materia prima y cada familia de boosting (LightGBM y XGBoost, en
version univariada y multivariada) muestrea decenas de configuraciones y evalua
cada una con el backtest de origen movil por MAPE puntual. Guarda el ranking
completo y la mejor configuracion por (materia, familia) en experiments/results.

El criterio de la busqueda es solo el punto: el intervalo se calibra despues con
prediccion conforme sobre la configuracion ganadora, de modo que la busqueda es
barata (una fit por horizonte) y se paraleliza sobre todas las configuraciones.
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
HORIZON = 3
MIN_TRAIN = 84          # 80 origenes: mas que los 68 de produccion, ranking mas estable
N_CONFIGS = 60          # configuraciones muestreadas por familia y materia

LGB_GRID = {
    "num_leaves": [7, 15, 31, 63],
    "max_depth": [2, 3, 4, 6, -1],
    "learning_rate": [0.01, 0.02, 0.05, 0.1],
    "n_estimators": [150, 300, 600, 1000],
    "min_child_samples": [3, 5, 10, 20],
    "subsample": [0.7, 0.8, 0.9, 1.0],
    "colsample_bytree": [0.7, 0.8, 0.9, 1.0],
    "reg_alpha": [0.0, 0.1, 0.5, 1.0],
    "reg_lambda": [0.0, 0.1, 0.5, 1.0],
}
XGB_GRID = {
    "max_depth": [2, 3, 4, 6],
    "learning_rate": [0.01, 0.02, 0.05, 0.1],
    "n_estimators": [150, 300, 600, 1000],
    "min_child_weight": [1, 3, 5, 10],
    "subsample": [0.7, 0.8, 0.9, 1.0],
    "colsample_bytree": [0.7, 0.8, 0.9, 1.0],
    "reg_alpha": [0.0, 0.1, 0.5, 1.0],
    "reg_lambda": [0.0, 0.5, 1.0, 2.0],
    "gamma": [0.0, 0.1, 0.5],
}


def sample_configs(grid: dict, n: int, seed: int, fixed: dict) -> list[dict]:
    rng = np.random.default_rng(seed)
    seen, out = set(), []
    while len(out) < n and len(seen) < 5000:
        cfg = {k: rng.choice(v).item() for k, v in grid.items()}
        key = tuple(sorted(cfg.items()))
        if key in seen:
            continue
        seen.add(key)
        cfg.update(fixed)
        out.append(cfg)
    return out


def eval_config(monthly, col, backend, mv, params):
    """MAPE puntual de una configuracion via rolling backtest."""
    import warnings as _w
    _w.filterwarnings("ignore")  # los workers loky no heredan el filtro del padre
    frame = monthly if mv else None
    target = col if mv else None
    pf = Z.make_boost_point(monthly[col], frame, target, backend=backend, params=params)
    r = rolling_origin_eval(monthly[col], pf, horizon=HORIZON, min_train=MIN_TRAIN)
    return r.mape


def search_family(monthly, col, backend, mv, seed):
    grid = LGB_GRID if backend == "lightgbm" else XGB_GRID
    fixed = {"num_threads": 1} if backend == "lightgbm" else {"n_jobs": 1}
    configs = sample_configs(grid, N_CONFIGS, seed, fixed)
    mapes = Parallel(n_jobs=11, prefer="processes")(
        delayed(eval_config)(monthly, col, backend, mv, c) for c in configs
    )
    ranked = sorted(zip(mapes, configs), key=lambda t: (np.inf if np.isnan(t[0]) else t[0]))
    return ranked


def main():
    monthly = pd.read_csv(
        ROOT / "data/processed/series_mensuales.csv", parse_dates=["Date"], index_col="Date"
    ).asfreq("MS")

    families = [
        ("lightgbm", False, "LGB-uni"),
        ("lightgbm", True, "LGB-MV"),
        ("xgboost", False, "XGB-uni"),
        ("xgboost", True, "XGB-MV"),
    ]

    out = {}
    for col in MATERIALS:
        out[col] = {}
        for seed, (backend, mv, label) in enumerate(families):
            t = time.time()
            ranked = search_family(monthly, col, backend, mv, seed=100 + seed)
            best_mape, best_cfg = ranked[0]
            out[col][label] = {
                "backend": backend, "mv": mv,
                "best_mape": round(float(best_mape), 4),
                "best_params": {k: v for k, v in best_cfg.items()
                                if k not in ("num_threads", "n_jobs")},
                "top5": [
                    {"mape": round(float(m), 4),
                     "params": {k: v for k, v in c.items() if k not in ("num_threads", "n_jobs")}}
                    for m, c in ranked[:5]
                ],
            }
            print(f"{col:9} {label:8} mejor MAPE={best_mape:6.3f}%  "
                  f"({time.time()-t:5.1f}s)  {out[col][label]['best_params']}")

    (RESULTS / "search_results.json").write_text(
        json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print("\nGuardado:", RESULTS / "search_results.json")


if __name__ == "__main__":
    main()
