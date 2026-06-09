"""Genera las figuras de proyecciones para el informe.

Produce cuatro imágenes en reports/figures/:
  - fig_materias_mensual.png   — proyecciones mensuales X/Y/Z: Modelo vs SMA3
  - fig_equipos_mensual.png    — proyecciones mensuales Equipo 1/2: Modelo vs SMA3
  - fig_materias_diario.png    — serie diaria reciente + proyección mensual: Modelo vs SMA3
  - fig_equipos_diario.png     — serie diaria reciente equipos + proyección mensual

Ejecución desde la raíz del proyecto:
    python reports/generate_figures.py
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import numpy as np
import pandas as pd

# ── Rutas ──────────────────────────────────────────────────────────────────
ROOT = Path(__file__).parent.parent
PROCESSED = ROOT / "data" / "processed"
MODELS = ROOT / "models"
OUT = ROOT / "reports" / "figures"
OUT.mkdir(parents=True, exist_ok=True)

# ── Estilo ─────────────────────────────────────────────────────────────────
BLUE = "#1565C0"
ORANGE = "#E65100"
BLUE_FILL = "#90CAF9"
ORANGE_FILL = "#FFCC80"
GRAY = "#B0BEC5"
HIST_COLOR = "#37474F"

plt.rcParams.update({
    "figure.facecolor": "white",
    "axes.facecolor": "#FAFAFA",
    "axes.grid": True,
    "grid.color": "#E0E0E0",
    "grid.linewidth": 0.6,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "font.size": 9,
    "axes.titlesize": 10,
    "axes.labelsize": 9,
    "legend.fontsize": 8,
    "legend.framealpha": 0.9,
    "xtick.labelsize": 8,
    "ytick.labelsize": 8,
})

# ── Carga de datos ─────────────────────────────────────────────────────────

def load_monthly() -> pd.DataFrame:
    df = pd.read_csv(PROCESSED / "series_mensuales.csv", parse_dates=["Date"], index_col="Date")
    return df.asfreq("MS")


def load_daily() -> pd.DataFrame:
    df = pd.read_csv(PROCESSED / "series_diarias.csv", parse_dates=["Date"], index_col="Date")
    return df.sort_index()


def load_forecast() -> dict:
    return json.loads((MODELS / "forecast_summary.json").read_text(encoding="utf-8"))


def sma3_projection(monthly: pd.DataFrame, col: str) -> tuple[list, list]:
    """Calcula la proyección SMA3: promedio de los últimos 3 meses, constante."""
    val = float(monthly[col].iloc[-3:].mean())
    dates = pd.date_range("2023-09-01", periods=3, freq="MS")
    return list(dates), [val, val, val]


# ── Helpers de formato ─────────────────────────────────────────────────────

def _fmt_month(ax):
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %Y"))
    ax.xaxis.set_major_locator(mdates.MonthLocator(interval=3))
    plt.setp(ax.get_xticklabels(), rotation=30, ha="right")


def _fmt_month_tight(ax):
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %y"))
    ax.xaxis.set_major_locator(mdates.MonthLocator(interval=2))
    plt.setp(ax.get_xticklabels(), rotation=30, ha="right")


def _add_forecast_band(ax, fc_dates, fc_mean, fc_lower, fc_upper, label_prefix: str, color, fill_color):
    """Dibuja línea + banda de IC 90% para el pronóstico."""
    ax.plot(fc_dates, fc_mean, "o--", color=color, linewidth=1.8,
            markersize=5, label=f"{label_prefix} – media", zorder=4)
    ax.fill_between(fc_dates, fc_lower, fc_upper,
                    color=fill_color, alpha=0.35, label=f"{label_prefix} – IC 90%")


def _add_sma3_line(ax, sma3_dates, sma3_vals, color=ORANGE):
    ax.plot(sma3_dates, sma3_vals, "s:", color=color, linewidth=1.8,
            markersize=5, label="SMA3 (proyección constante)", zorder=4)


def _vline(ax, date):
    ax.axvline(date, color="#90A4AE", linewidth=1.0, linestyle="--", zorder=2)


# ══════════════════════════════════════════════════════════════════════════
# FIGURA 1 – Proyecciones mensuales de materias primas
# ══════════════════════════════════════════════════════════════════════════

def fig_materias_mensual(monthly: pd.DataFrame, forecast: dict):
    materials = [
        ("Price_X", "X", "Materia prima X"),
        ("Price_Y", "Y", "Materia prima Y"),
        ("Price_Z", "Z", "Materia prima Z"),
    ]
    # Mostrar los últimos 24 meses de historia
    hist = monthly.loc["2021-09-01":]
    sep_2023 = pd.Timestamp("2023-09-01")

    fig, axes = plt.subplots(1, 3, figsize=(13, 4.2), sharey=False)
    fig.suptitle("Proyecciones mensuales de materias primas — Modelo vs SMA3",
                 fontsize=11, fontweight="bold", y=1.01)

    for ax, (col, short, title) in zip(axes, materials):
        # Historia
        ax.plot(hist.index, hist[col], color=HIST_COLOR, linewidth=1.2,
                label="Observado", zorder=3)

        # Pronóstico modelo
        fc = forecast[col]
        fc_dates = pd.to_datetime(fc["dates"])
        _add_forecast_band(ax, fc_dates, fc["mean"], fc["lower"], fc["upper"],
                           "Modelo", BLUE, BLUE_FILL)

        # SMA3
        sma3_dates, sma3_vals = sma3_projection(monthly, col)
        _add_sma3_line(ax, sma3_dates, sma3_vals)

        # Línea de corte
        _vline(ax, sep_2023)
        ax.set_title(title)
        ax.set_xlabel("")
        _fmt_month(ax)

    axes[0].set_ylabel("Precio")
    axes[0].legend(loc="upper left")
    fig.tight_layout()
    path = OUT / "fig_materias_mensual.png"
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Guardado: {path}")


# ══════════════════════════════════════════════════════════════════════════
# FIGURA 2 – Proyecciones mensuales de costos de equipos
# ══════════════════════════════════════════════════════════════════════════

def fig_equipos_mensual(monthly: pd.DataFrame, forecast: dict, daily: pd.DataFrame):
    # Construir serie mensual de costos desde datos diarios (promedio mensual)
    eq_monthly = daily[["Price_Equipo1", "Price_Equipo2"]].resample("MS").mean()
    hist = eq_monthly.loc["2021-09-01":]
    sep_2023 = pd.Timestamp("2023-09-01")

    equipos = [
        ("equipo1", "Price_Equipo1", "Equipo 1"),
        ("equipo2", "Price_Equipo2", "Equipo 2"),
    ]
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2))
    fig.suptitle("Proyecciones mensuales de costos de equipos — Modelo vs SMA3",
                 fontsize=11, fontweight="bold", y=1.01)

    for ax, (fc_key, hist_col, title) in zip(axes, equipos):
        ax.plot(hist.index, hist[hist_col], color=HIST_COLOR, linewidth=1.2,
                label="Observado", zorder=3)

        fc = forecast[fc_key]
        fc_dates = pd.to_datetime(fc["dates"])
        _add_forecast_band(ax, fc_dates, fc["mean"], fc["lower"], fc["upper"],
                           "Modelo", BLUE, BLUE_FILL)

        # SMA3 a partir de la serie mensual del equipo
        sma3_val = float(eq_monthly[hist_col].iloc[-3:].mean())
        sma3_dates = list(pd.date_range("2023-09-01", periods=3, freq="MS"))
        _add_sma3_line(ax, sma3_dates, [sma3_val] * 3)

        _vline(ax, sep_2023)
        ax.set_title(title)
        _fmt_month(ax)

    axes[0].set_ylabel("Costo estimado")
    axes[0].legend(loc="upper left")
    fig.tight_layout()
    path = OUT / "fig_equipos_mensual.png"
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Guardado: {path}")


# ══════════════════════════════════════════════════════════════════════════
# FIGURA 3 – Vista diaria de materias primas + proyección mensual superpuesta
# ══════════════════════════════════════════════════════════════════════════

def fig_materias_diario(daily: pd.DataFrame, forecast: dict, monthly: pd.DataFrame):
    materials = [
        ("Price_X", "Price_X", "Materia prima X"),
        ("Price_Y", "Price_Y", "Materia prima Y"),
        ("Price_Z", "Price_Z", "Materia prima Z"),
    ]
    # Últimos 18 meses de datos diarios
    hist = daily.loc["2022-03-01":"2023-08-31"]
    sep_2023 = pd.Timestamp("2023-09-01")

    # Extender eje X hasta fin de noviembre 2023
    x_end = pd.Timestamp("2023-12-01")

    fig, axes = plt.subplots(1, 3, figsize=(13, 4.2))
    fig.suptitle("Serie diaria con proyección mensual superpuesta — Modelo vs SMA3",
                 fontsize=11, fontweight="bold", y=1.01)

    for ax, (daily_col, fc_key, title) in zip(axes, materials):
        # Serie diaria histórica
        ax.plot(hist.index, hist[daily_col], color=HIST_COLOR, linewidth=0.7,
                alpha=0.9, label="Diario observado", zorder=3)

        # Proyección modelo como función escalonada mensual
        fc = forecast[fc_key]
        fc_dates = pd.to_datetime(fc["dates"])
        # Dibujar cada mes como un segmento horizontal con IC
        for i, (d, m, lo, hi) in enumerate(zip(fc_dates, fc["mean"], fc["lower"], fc["upper"])):
            next_d = d + pd.offsets.MonthEnd(0) + pd.Timedelta(days=1)
            seg_x = [d, min(next_d, x_end)]
            ax.plot(seg_x, [m, m], color=BLUE, linewidth=2.2, zorder=5,
                    label="Modelo (media)" if i == 0 else None)
            ax.fill_between(seg_x, [lo, lo], [hi, hi],
                            color=BLUE_FILL, alpha=0.35,
                            label="Modelo (IC 90%)" if i == 0 else None)

        # SMA3 como línea horizontal constante
        sma3_val = float(monthly[fc_key].iloc[-3:].mean())
        ax.hlines(sma3_val, sep_2023, x_end, colors=ORANGE,
                  linewidths=2.0, linestyles=":", label="SMA3", zorder=5)

        _vline(ax, sep_2023)
        ax.set_xlim(hist.index[0], x_end)
        ax.set_title(title)
        _fmt_month_tight(ax)

    axes[0].set_ylabel("Precio")
    axes[0].legend(loc="upper left")
    fig.tight_layout()
    path = OUT / "fig_materias_diario.png"
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Guardado: {path}")


# ══════════════════════════════════════════════════════════════════════════
# FIGURA 4 – Vista diaria de equipos + proyección mensual superpuesta
# ══════════════════════════════════════════════════════════════════════════

def fig_equipos_diario(daily: pd.DataFrame, forecast: dict, monthly_eq: pd.DataFrame):
    equipos = [
        ("Price_Equipo1", "equipo1", "Equipo 1"),
        ("Price_Equipo2", "equipo2", "Equipo 2"),
    ]
    hist = daily.loc["2022-03-01":"2023-08-31"]
    sep_2023 = pd.Timestamp("2023-09-01")
    x_end = pd.Timestamp("2023-12-01")

    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2))
    fig.suptitle("Serie diaria de equipos con proyección mensual superpuesta — Modelo vs SMA3",
                 fontsize=11, fontweight="bold", y=1.01)

    for ax, (daily_col, fc_key, title) in zip(axes, equipos):
        ax.plot(hist.index, hist[daily_col], color=HIST_COLOR, linewidth=0.7,
                alpha=0.9, label="Diario observado", zorder=3)

        fc = forecast[fc_key]
        fc_dates = pd.to_datetime(fc["dates"])
        for i, (d, m, lo, hi) in enumerate(zip(fc_dates, fc["mean"], fc["lower"], fc["upper"])):
            next_d = d + pd.offsets.MonthEnd(0) + pd.Timedelta(days=1)
            seg_x = [d, min(next_d, x_end)]
            ax.plot(seg_x, [m, m], color=BLUE, linewidth=2.2, zorder=5,
                    label="Modelo (media)" if i == 0 else None)
            ax.fill_between(seg_x, [lo, lo], [hi, hi],
                            color=BLUE_FILL, alpha=0.35,
                            label="Modelo (IC 90%)" if i == 0 else None)

        # SMA3 del equipo (de la serie diaria remuestreada mensualmente)
        sma3_val = float(monthly_eq[daily_col].iloc[-3:].mean())
        ax.hlines(sma3_val, sep_2023, x_end, colors=ORANGE,
                  linewidths=2.0, linestyles=":", label="SMA3", zorder=5)

        _vline(ax, sep_2023)
        ax.set_xlim(hist.index[0], x_end)
        ax.set_title(title)
        _fmt_month_tight(ax)

    axes[0].set_ylabel("Costo estimado")
    axes[0].legend(loc="upper left")
    fig.tight_layout()
    path = OUT / "fig_equipos_diario.png"
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Guardado: {path}")


# ══════════════════════════════════════════════════════════════════════════
# MAIN
# ══════════════════════════════════════════════════════════════════════════

def main():
    print("Cargando datos...")
    monthly = load_monthly()
    daily = load_daily()
    forecast = load_forecast()

    # Serie mensual de equipos construida desde datos diarios
    eq_monthly = daily[["Price_Equipo1", "Price_Equipo2"]].resample("MS").mean()

    print("Generando figuras...")
    fig_materias_mensual(monthly, forecast)
    fig_equipos_mensual(monthly, forecast, daily)
    fig_materias_diario(daily, forecast, monthly)
    fig_equipos_diario(daily, forecast, eq_monthly)

    print("Todas las figuras generadas en reports/figures/")


if __name__ == "__main__":
    main()
