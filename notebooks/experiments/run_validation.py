"""Validacion out-of-sample con datos posteriores al entrenamiento.

Los archivos crudos de las materias primas contienen observaciones mas alla del
rango con el que se entrenaron los modelos (el historico de equipos termina el
2023-08-31). Esas observaciones nunca se usaron para ajustar ni para seleccionar
el modelo, por lo que constituyen un conjunto de prueba genuinamente fuera de
muestra: la prueba mas exigente y honesta de la capacidad predictiva.

Cobertura real del periodo posterior al entrenamiento:
  - X: ~7 meses completos (2023-09 a 2024-03). Validacion solida.
  - Y: ~2 semanas (2023-09-01 a 2023-09-12). Marginal, no puntuable a nivel mes.
  - Z: sin datos posteriores (termina exactamente en 2023-08-31).

Por eso la validacion cuantitativa se concentra en X, la unica serie con futuro
real suficiente. Se ajusta el sistema VECM con los datos de entrenamiento, se
proyecta el horizonte y se compara la trayectoria pronosticada de X contra los
valores observados reales, reportando MAPE y cobertura del intervalo del 90%
fuera de muestra y dejando una figura para el informe.
"""
from __future__ import annotations

import json
import warnings
import logging
from pathlib import Path

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
logging.disable(logging.CRITICAL)

import sys
HERE = Path(__file__).parent
ROOT = HERE.parent.parent
sys.path.insert(0, str(ROOT))

from src.data.ingest import read_series
from src.models.vecm_model import VecmModel

RESULTS = HERE / "results"
RESULTS.mkdir(exist_ok=True)
FIGURES = ROOT / "reports" / "figures"
FIGURES.mkdir(parents=True, exist_ok=True)

MATERIALS = ["Price_X", "Price_Y", "Price_Z"]
TRAIN_END = "2023-08-31"
VAL_HORIZON = 7          # meses a validar fuera de muestra
CONFIDENCE = 0.90


def _monthly_actuals() -> dict[str, pd.Series]:
    """Serie mensual (promedio del mes) de cada materia desde el archivo crudo."""
    out = {}
    for f, col in [("X", "Price_X"), ("Y", "Price_Y"), ("Z", "Price_Z")]:
        s = read_series(ROOT / "data" / "raw" / f"{f}.csv", col)
        if isinstance(s, pd.DataFrame):       # read_series entrega un DataFrame de 1 col
            s = s[col] if col in s.columns else s.iloc[:, 0]
        m = s.resample("MS").mean()
        m = m[~m.index.duplicated(keep="last")]
        out[col] = m
    return out


def main():
    # Entrenamiento: serie mensual ya procesada (las tres alineadas, hasta 2023-08)
    monthly = pd.read_csv(
        ROOT / "data/processed/series_mensuales.csv", parse_dates=["Date"], index_col="Date"
    ).asfreq("MS")[MATERIALS]

    # Reales mensuales posteriores al entrenamiento, por materia
    actuals = _monthly_actuals()

    # Ajuste del sistema VECM sobre el entrenamiento y proyeccion del horizonte
    fc = {}
    for col in MATERIALS:
        model = VecmModel(target=col, frame=monthly).fit(monthly[col])
        fc[col] = model.predict(horizon=VAL_HORIZON, confidence_level=CONFIDENCE)

    # Puntuacion fuera de muestra por materia (donde haya futuro real suficiente)
    report = {}
    for col in MATERIALS:
        proj = fc[col]
        # Diccionario {mes: valor real}, lookup inequivoco
        real_map = {pd.Timestamp(k): float(v) for k, v in actuals[col].items()}
        # El ultimo mes del crudo puede ser parcial; se descarta para no sesgar
        # el promedio mensual. Para X (fin 2024-04-04) eso excluye abril 2024.
        last_raw_month = pd.Timestamp(actuals[col].index.max())
        # Meses del horizonte con un real disponible y no parcial
        common = [pd.Timestamp(d) for d in proj.index
                  if pd.Timestamp(d) in real_map
                  and not np.isnan(real_map[pd.Timestamp(d)])
                  and pd.Timestamp(d) != last_raw_month]
        rows = []
        for d in common:
            yhat = float(proj.loc[d, "mean"])
            lo = float(proj.loc[d, "lower"])
            hi = float(proj.loc[d, "upper"])
            y = real_map[d]
            rows.append({
                "mes": str(d.date()),
                "real": round(y, 2),
                "pron": round(yhat, 2),
                "lower": round(lo, 2),
                "upper": round(hi, 2),
                "ape": round(abs(y - yhat) / abs(y) * 100, 2),
                "dentro_ic": bool(lo <= y <= hi),
            })
        if rows:
            mape = float(np.mean([r["ape"] for r in rows]))
            cov = float(np.mean([r["dentro_ic"] for r in rows]))
            report[col] = {"n_meses": len(rows), "MAPE_oos": round(mape, 2),
                           "Cobertura90_oos": round(cov, 3), "detalle": rows}
        else:
            report[col] = {"n_meses": 0, "nota": "sin datos posteriores suficientes"}

    print("===== Validacion fuera de muestra (datos posteriores a 2023-08-31) =====\n")
    for col in MATERIALS:
        r = report[col]
        if r["n_meses"]:
            print(f"{col}: {r['n_meses']} meses  MAPE_oos={r['MAPE_oos']}%  "
                  f"Cobertura90_oos={r['Cobertura90_oos']}")
        else:
            print(f"{col}: {r.get('nota','sin datos')}")

    (RESULTS / "validation.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print("\nGuardado:", RESULTS / "validation.json")

    _figura(monthly, fc, actuals, report)


def _figura(monthly, fc, actuals, report):
    """Figura de validacion OOS: foco en X (unica con futuro real suficiente)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import matplotlib.dates as mdates

    plt.rcParams.update({
        "figure.facecolor": "white", "axes.facecolor": "#FAFAFA",
        "axes.grid": True, "grid.color": "#E0E0E0", "grid.linewidth": 0.6,
        "axes.spines.top": False, "axes.spines.right": False,
        "font.size": 9, "axes.titlesize": 10, "legend.fontsize": 8,
        "xtick.labelsize": 8, "ytick.labelsize": 8,
    })
    BLUE, FILL, HIST, REAL = "#1565C0", "#90CAF9", "#37474F", "#C62828"

    fig, ax = plt.subplots(figsize=(9, 4.6))
    col = "Price_X"
    hist = monthly[col].loc["2021-09-01":]
    proj = fc[col]
    real = actuals[col]
    cut = pd.Timestamp("2023-09-01")

    ax.plot(hist.index, hist.values, color=HIST, linewidth=1.3, label="Entrenamiento (mensual)", zorder=3)
    # enlazar el ultimo punto historico con el pronostico
    anchor_x = [hist.index[-1], proj.index[0]]
    anchor_y = [hist.values[-1], proj["mean"].iloc[0]]
    ax.plot(anchor_x, anchor_y, color=BLUE, linewidth=1.8, linestyle="--", zorder=4)
    ax.plot(proj.index, proj["mean"], "o--", color=BLUE, linewidth=1.8, markersize=5,
            label="Pronostico VECM", zorder=5)
    ax.fill_between(proj.index, proj["lower"], proj["upper"], color=FILL, alpha=0.35,
                    label="IC 90%")
    real_h = real.reindex(proj.index).dropna()
    ax.plot(real_h.index, real_h.values, "D", color=REAL, markersize=6,
            label="Real observado (fuera de muestra)", zorder=6)

    ax.axvline(cut, color="#90A4AE", linewidth=1.0, linestyle="--", zorder=2)
    r = report[col]
    txt = f"MAPE fuera de muestra: {r['MAPE_oos']}%   Cobertura IC90: {int(r['Cobertura90_oos']*100)}%   ({r['n_meses']} meses)"
    ax.set_title("Validacion fuera de muestra — Materia prima X\n" + txt)
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %Y"))
    ax.xaxis.set_major_locator(mdates.MonthLocator(interval=2))
    plt.setp(ax.get_xticklabels(), rotation=30, ha="right")
    ax.set_ylabel("Precio")
    ax.legend(loc="upper left")
    fig.tight_layout()
    path = FIGURES / "fig_validacion_oos.png"
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print("Guardado:", path)


if __name__ == "__main__":
    main()
