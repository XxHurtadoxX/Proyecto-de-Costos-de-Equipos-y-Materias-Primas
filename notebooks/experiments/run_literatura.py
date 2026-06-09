"""Evaluacion de los metodos propuestos en la literatura revisada (notebooks/literatura).

Se implementaron y probaron, con el mismo backtest de origen movil y las mismas
metricas propias (MASE, CRPS, Winkler), dos familias destacadas en los articulos:

  - Analisis Espectral Singular (SSA), aplicado a commodities en el articulo de
    Production 2023 (corn/soybean/sugar). Descompone la serie en senal + ruido y
    proyecta la senal con la relacion de recurrencia lineal.
  - Volatilidad condicional GARCH(1,1) para el intervalo (Ahmar et al. 2025;
    Bank of Canada wp06-14), que ensancha la banda en epocas turbulentas.

Conclusion (ver tabla): sobre estas series mensuales, cercanas a un paseo
aleatorio, ninguno supera al VAR. El SSA extrapola ciclos espurios y se degrada
en punto y cobertura; el GARCH apenas mueve el intervalo porque el agrupamiento
de volatilidad mensual es debil. Se documentan como evaluados y no adoptados.
"""
from __future__ import annotations

import sys
import json
import warnings
import logging
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).parent
ROOT = HERE.parent.parent          # notebooks/experiments -> raiz del proyecto
sys.path.insert(0, str(HERE))      # para importar harness/models_zoo
sys.path.insert(0, str(ROOT))      # para importar el paquete src
warnings.filterwarnings("ignore")
logging.disable(logging.CRITICAL)

import harness as H
import models_zoo as Z
RESULTS = HERE / "results"
RESULTS.mkdir(exist_ok=True)

MATERIALS = ["Price_X", "Price_Y", "Price_Z"]
MIN_TRAINS = [72, 80, 88, 96]


def avg(monthly, col, mk):
    rs = [H.rolling_origin_eval(monthly[col], mk(), 3, mt) for mt in MIN_TRAINS]
    return {
        "MASE": round(float(np.mean([r.mase for r in rs])), 3),
        "CRPS": round(float(np.mean([r.crps for r in rs])), 2),
        "Winkler": round(float(np.mean([r.winkler for r in rs])), 2),
        "MAPE": round(float(np.mean([r.mape for r in rs])), 3),
        "Cobertura90": round(float(np.mean([r.coverage for r in rs])), 3),
        "Planitud": round(float(np.mean([r.flatness for r in rs])), 4),
    }


def main():
    monthly = pd.read_csv(
        ROOT / "data/processed/series_mensuales.csv", parse_dates=["Date"], index_col="Date"
    ).asfreq("MS")

    table = {}
    for col in MATERIALS:
        cands = {
            "VAR (adoptado)": lambda c=col: Z.make_var(monthly[c], monthly, c),
            "VAR+GARCH(1,1)": lambda c=col: Z.make_var_garch(monthly[c], monthly, c),
            "SSA (L=24,r=4)": lambda c=col: Z.make_ssa(monthly[c], 24, 4),
            "SSA (L=12,r=3)": lambda c=col: Z.make_ssa(monthly[c], 12, 3),
        }
        table[col] = {name: avg(monthly, col, mk) for name, mk in cands.items()}
        print(f"=== {col} ===")
        print(pd.DataFrame(table[col]).T.to_string())
        print()

    (RESULTS / "literatura.json").write_text(
        json.dumps(table, indent=2, ensure_ascii=False), encoding="utf-8")
    print("Guardado:", RESULTS / "literatura.json")


if __name__ == "__main__":
    main()
