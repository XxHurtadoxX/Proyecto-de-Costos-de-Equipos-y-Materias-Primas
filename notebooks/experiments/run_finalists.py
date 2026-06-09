"""Evaluacion final: precision Y calibracion del intervalo de los finalistas.

Toma las mejores configuraciones de ML halladas por run_search y las enfrenta a
los modelos clasicos, esta vez midiendo las dos dimensiones que importan:
MAPE puntual y cobertura del IC 90%. Los modelos de ML usan intervalo conforme;
los clasicos, su intervalo nativo (analitico o Monte Carlo).

La decision por materia prima no se toma solo por el menor MAPE: un modelo con
intervalo descalibrado (cobertura lejos del 90%) es inservible para presupuestar
con incertidumbre, por mas que acierte el punto.
"""
from __future__ import annotations

import json
import time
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
HORIZON = 3
MIN_TRAIN = 84


def main():
    monthly = pd.read_csv(
        ROOT / "data/processed/series_mensuales.csv", parse_dates=["Date"], index_col="Date"
    ).asfreq("MS")
    search = json.loads((RESULTS / "search_results.json").read_text(encoding="utf-8"))

    table = {}
    for col in MATERIALS:
        rows = {}

        # Clasicos
        rows["ARIMA-log"] = rolling_origin_eval(
            monthly[col], Z.make_sarima(monthly[col]), HORIZON, MIN_TRAIN)
        rows["ETS"] = rolling_origin_eval(
            monthly[col], Z.make_ets(monthly[col]), HORIZON, MIN_TRAIN)
        rows["Theta"] = rolling_origin_eval(
            monthly[col], Z.make_theta(monthly[col]), HORIZON, MIN_TRAIN)
        rows["VAR"] = rolling_origin_eval(
            monthly[col], Z.make_var(monthly[col], monthly, col), HORIZON, MIN_TRAIN)

        # Mejor ML por familia, con intervalo conforme
        for label, info in search[col].items():
            params = dict(info["best_params"])
            params.update({"num_threads": 1} if info["backend"] == "lightgbm" else {"n_jobs": 1})
            frame = monthly if info["mv"] else None
            target = col if info["mv"] else None
            pf = Z.make_boost_conformal(
                monthly[col], frame, target, backend=info["backend"], params=params)
            rows[f"{label}+conf"] = rolling_origin_eval(monthly[col], pf, HORIZON, MIN_TRAIN)

        # Mejor LGB-MV tambien en version cuantil, para contrastar
        if "LGB-MV" in search[col]:
            params = dict(search[col]["LGB-MV"]["best_params"]); params["num_threads"] = 1
            pf = Z.make_boost_quantile(monthly[col], monthly, col, params=params)
            rows["LGB-MV quantil"] = rolling_origin_eval(monthly[col], pf, HORIZON, MIN_TRAIN)

        table[col] = {name: r.as_row() for name, r in rows.items()}

        print(f"\n===== {col} =====")
        df = pd.DataFrame(table[col]).T
        print(df.to_string())

    (RESULTS / "finalists.json").write_text(
        json.dumps(table, indent=2, ensure_ascii=False), encoding="utf-8")
    print("\nGuardado:", RESULTS / "finalists.json")


if __name__ == "__main__":
    main()
