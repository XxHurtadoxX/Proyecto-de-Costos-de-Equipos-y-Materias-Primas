"""Robustez de la decision X->VAR e Y->ARIMA frente al numero de origenes.

Una eleccion de modelo es creible solo si no depende del corte arbitrario del
backtest. Este script repite la comparacion ARIMA-log vs VAR para cada materia
prima variando min_train (y por tanto el numero de origenes evaluados), y guarda
la tabla. Si el ganador se mantiene al mover el corte, la decision es robusta y
no un artefacto de pocos folds.
"""
from __future__ import annotations

import json
import warnings
import logging
from pathlib import Path

import pandas as pd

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
MATERIALS = ["Price_X", "Price_Y", "Price_Z"]
MIN_TRAINS = [78, 84, 90, 96, 108]


def main():
    monthly = pd.read_csv(
        ROOT / "data/processed/series_mensuales.csv", parse_dates=["Date"], index_col="Date"
    ).asfreq("MS")

    out = {}
    for col in MATERIALS:
        out[col] = []
        for mt in MIN_TRAINS:
            a = rolling_origin_eval(monthly[col], Z.make_sarima(monthly[col]), 3, mt)
            v = rolling_origin_eval(monthly[col], Z.make_var(monthly[col], monthly, col), 3, mt)
            out[col].append({
                "min_train": mt, "origenes": a.n_origins,
                "arima_mape": round(a.mape, 3), "arima_cov": round(a.coverage, 3),
                "var_mape": round(v.mape, 3), "var_cov": round(v.coverage, 3),
                "ganador": "VAR" if v.mape < a.mape else "ARIMA",
            })
        print(col, "->", [r["ganador"] for r in out[col]])

    (RESULTS / "robustness.json").write_text(
        json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    print("Guardado:", RESULTS / "robustness.json")


if __name__ == "__main__":
    main()
