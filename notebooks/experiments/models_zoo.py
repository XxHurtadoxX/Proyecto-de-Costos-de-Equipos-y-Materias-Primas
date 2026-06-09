"""Bateria de modelos para la busqueda exhaustiva.

Cada constructor devuelve una funcion predict_fn(cut, n_steps, cl) que entrena
solo con el pasado y devuelve (media, inferior, superior). Se cubren cuatro
familias:

  1. Clasicos univariados: ARIMA-log, ETS, Theta. Intervalos analiticos.
  2. Clasico multivariado: VAR. Intervalos por Monte Carlo.
  3. ML puntual + conformal: el boosting da el punto y la prediccion conforme
     calibra el intervalo con los residuos fuera de muestra de la cola de
     entrenamiento. Asi se conserva la precision del arbol SIN heredar sus
     intervalos demasiado estrechos.
  4. ML cuantil: boosting con perdida pinball para predecir directamente los
     cuantiles 5, 50 y 95. Es la via principista para que un arbol entregue un
     intervalo en vez de un punto.

Las familias 3 y 4 existen precisamente para resolver el hallazgo del notebook:
los arboles ganaban el MAPE puntual pero su cobertura caia al ~20%.
"""
from __future__ import annotations

import warnings
from typing import Callable

import numpy as np
import pandas as pd

from src.models.ml_forecast import make_technical_features

PredictFn = Callable[[int, int, float], tuple[np.ndarray, np.ndarray, np.ndarray]]


# ───────────────────────── Clasicos (reutilizan src/models) ──────────────────
def make_sarima(series: pd.Series) -> PredictFn:
    from src.models.sarima_model import SarimaModel

    def pf(cut, n_steps, cl):
        m = SarimaModel().fit(series.iloc[:cut])
        fc = m.predict(n_steps, cl)
        return fc["mean"].values, fc["lower"].values, fc["upper"].values
    return pf


def make_ets(series: pd.Series) -> PredictFn:
    from src.models.ets_model import EtsModel

    def pf(cut, n_steps, cl):
        m = EtsModel().fit(series.iloc[:cut])
        fc = m.predict(n_steps, cl)
        return fc["mean"].values, fc["lower"].values, fc["upper"].values
    return pf


def make_theta(series: pd.Series) -> PredictFn:
    from statsmodels.tsa.forecasting.theta import ThetaModel

    def pf(cut, n_steps, cl):
        s = series.iloc[:cut].dropna().astype(float)
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore")
            res = ThetaModel(s, period=12).fit()
            fc = res.forecast(n_steps).values
            ci = res.prediction_intervals(n_steps, alpha=1 - cl)
        return fc, ci.iloc[:, 0].values, ci.iloc[:, 1].values
    return pf


def make_var(series: pd.Series, frame: pd.DataFrame, target: str,
             n_sim: int = 5000) -> PredictFn:
    from src.models.var_model import VarModel

    def pf(cut, n_steps, cl):
        m = VarModel(target=target, frame=frame, n_sim=n_sim).fit(series.iloc[:cut])
        fc = m.predict(n_steps, cl)
        return fc["mean"].values, fc["lower"].values, fc["upper"].values
    return pf


def make_var_bic(series: pd.Series, frame: pd.DataFrame, target: str,
                 max_lags: int = 6, n_sim: int = 5000) -> PredictFn:
    """VAR con memoria extendida: cota de rezagos mas alta (6) y seleccion por
    BIC en lugar de AIC. El BIC penaliza con mas fuerza el sobreajuste, de modo
    que solo conserva los rezagos que aportan senal real. La pregunta empirica es
    si una memoria mas larga genera curvatura sin disparar el error."""
    from src.models.var_model import VarModel

    def pf(cut, n_steps, cl):
        m = VarModel(target=target, frame=frame, max_lags=max_lags, ic="bic",
                     n_sim=n_sim).fit(series.iloc[:cut])
        fc = m.predict(n_steps, cl)
        return fc["mean"].values, fc["lower"].values, fc["upper"].values
    return pf


def make_vecm(series: pd.Series, frame: pd.DataFrame, target: str,
              k_ar_diff: int = 1) -> PredictFn:
    """Modelo de correccion de error vectorial. Para un sistema cointegrado, el
    termino de correccion de error introduce una fuerza que atrae cada serie a su
    equilibrio de largo plazo cuando se desvia, generando ondas y curvatura
    estructural en el horizonte en vez de una linea plana. El rango de
    cointegracion se elige por la prueba de la traza de Johansen dentro del fit."""
    from src.models.vecm_model import VecmModel

    def pf(cut, n_steps, cl):
        m = VecmModel(target=target, frame=frame, k_ar_diff=k_ar_diff).fit(series.iloc[:cut])
        fc = m.predict(n_steps, cl)
        return fc["mean"].values, fc["lower"].values, fc["upper"].values
    return pf


def johansen_report(frame: pd.DataFrame, det_order: int = 0, k_ar_diff: int = 1) -> dict:
    """Prueba de cointegracion de Johansen (traza) sobre el sistema en logaritmo.

    Devuelve, para cada hipotesis nula r<=k, el estadistico de la traza y los
    valores criticos al 90/95/99%, mas el rango de cointegracion seleccionado al
    5%. Es el paso previo obligado para justificar el VECM: si el rango es 0 no
    hay cointegracion y el VECM se reduce a un VAR en diferencias.
    """
    from statsmodels.tsa.vector_ar.vecm import coint_johansen, select_coint_rank

    log_frame = np.log(frame.dropna())
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore")
        jo = coint_johansen(log_frame, det_order, k_ar_diff)
        sel = select_coint_rank(log_frame, det_order=det_order, k_ar_diff=k_ar_diff, signif=0.05)
    n = log_frame.shape[1]
    filas = []
    for i in range(n):
        filas.append({
            "H0": f"r<={i}",
            "traza": float(jo.lr1[i]),
            "cv_90": float(jo.cvt[i, 0]),
            "cv_95": float(jo.cvt[i, 1]),
            "cv_99": float(jo.cvt[i, 2]),
            "rechaza_95": bool(jo.lr1[i] > jo.cvt[i, 1]),
        })
    return {"rango_seleccionado_5pct": int(sel.rank), "traza": filas}


# ───────────── Clasicos NO planos (con dinamica, no paseo aleatorio) ──────────
def _adf_d(s: pd.Series, maxd: int = 2) -> int:
    from statsmodels.tsa.stattools import adfuller
    cur = s.copy()
    for d in range(maxd):
        if adfuller(cur.dropna(), autolag="AIC")[1] <= 0.05:
            return d
        cur = cur.diff()
    return maxd


def make_arima_drift(series: pd.Series, max_p: int = 2, max_q: int = 2) -> PredictFn:
    """ARIMA sobre logaritmo CON deriva: el termino de tendencia evita el
    pronostico plano del ARIMA(p,1,q) sin constante. La deriva da una pendiente
    determinista coherente con el momentum reciente."""
    from statsmodels.tsa.arima.model import ARIMA

    def pf(cut, n_steps, cl):
        s = series.iloc[:cut].dropna().astype(float)
        work = np.log(s)
        d = _adf_d(work)
        trend = "t" if d >= 1 else "c"   # con d>=1 't' actua como deriva
        best = (np.inf, None)
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore")
            for p in range(max_p + 1):
                for q in range(max_q + 1):
                    if p == 0 and q == 0:
                        continue
                    try:
                        r = ARIMA(work, order=(p, d, q), trend=trend).fit(
                            method_kwargs={"maxiter": 250, "disp": False})
                        if np.isfinite(r.aic) and r.aic < best[0]:
                            best = (r.aic, r)
                    except Exception:
                        pass
        if best[1] is None:
            return np.full(n_steps, float(s.iloc[-1])), np.full(n_steps, np.nan), np.full(n_steps, np.nan)
        fc = best[1].get_forecast(steps=n_steps).summary_frame(alpha=1 - cl)
        return (np.exp(fc["mean"].values), np.exp(fc["mean_ci_lower"].values),
                np.exp(fc["mean_ci_upper"].values))
    return pf


def make_ets_damped(series: pd.Series) -> PredictFn:
    """Holt con tendencia amortiguada (damped): extrapola el momentum reciente
    pero lo aplana de forma suave. Nunca colapsa en una linea horizontal pura."""
    from statsmodels.tsa.exponential_smoothing.ets import ETSModel

    def pf(cut, n_steps, cl):
        s = series.iloc[:cut].dropna().astype(float)
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore")
            res = ETSModel(s, error="add", trend="add", damped_trend=True,
                           seasonal=None).fit(disp=False)
            pred = res.get_prediction(start=len(s), end=len(s) + n_steps - 1)
            fr = pred.summary_frame(alpha=1 - cl)
        lo = fr.get("pi_lower", fr["mean"]).values
        hi = fr.get("pi_upper", fr["mean"]).values
        return fr["mean"].values, lo, hi
    return pf


def make_ar_levels(series: pd.Series, max_lags: int = 6) -> PredictFn:
    """Autorregresivo sobre el logaritmo en NIVELES con tendencia (trend='ct').
    Es un modelo de reversion a la media: el precio vuelve hacia un nivel de
    equilibrio (posiblemente con tendencia), la hipotesis economica clasica para
    materias primas. Da un pronostico curvo, no plano."""
    from statsmodels.tsa.ar_model import AutoReg

    def pf(cut, n_steps, cl):
        s = series.iloc[:cut].dropna().astype(float)
        work = np.log(s)
        # Orden por AIC sobre una malla corta.
        best = (np.inf, None, None)
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore")
            for p in range(1, max_lags + 1):
                try:
                    r = AutoReg(work, lags=p, trend="ct", old_names=False).fit()
                    if np.isfinite(r.aic) and r.aic < best[0]:
                        best = (r.aic, r, p)
                except Exception:
                    pass
        if best[1] is None:
            return np.full(n_steps, float(s.iloc[-1])), np.full(n_steps, np.nan), np.full(n_steps, np.nan)
        res = best[1]
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore")
            pred = res.get_prediction(start=len(work), end=len(work) + n_steps - 1)
            mean = pred.predicted_mean
            ci = pred.conf_int(alpha=1 - cl)
        ci = np.asarray(ci)
        return np.exp(np.asarray(mean)), np.exp(ci[:, 0]), np.exp(ci[:, 1])
    return pf


# ───────────────────────── Ingenieria de caracteristicas ─────────────────────
def _feature_matrix(series: pd.Series, frame: pd.DataFrame | None, target: str | None,
                    cross_keys=("ret1", "ret3", "mom_6")) -> pd.DataFrame:
    """Caracteristicas tecnicas propias y, si hay marco, cruzadas de otras series."""
    feats = make_technical_features(series)
    if frame is not None and target is not None:
        context = frame.loc[series.index]
        for other in frame.columns:
            if other == target:
                continue
            of = make_technical_features(context[other])
            short = other.replace("Price_", "")
            for k in cross_keys:
                if k in of.columns:
                    feats[f"{short}_{k}"] = of[k]
    return feats


def _lgb(params: dict):
    from lightgbm import LGBMRegressor
    base = dict(n_estimators=300, num_leaves=15, max_depth=4, learning_rate=0.05,
                min_child_samples=5, subsample=0.9, colsample_bytree=0.9,
                random_state=77, verbose=-1)
    base.update(params)
    return LGBMRegressor(**base)


def _xgb(params: dict):
    from xgboost import XGBRegressor
    base = dict(n_estimators=300, max_depth=3, learning_rate=0.05, subsample=0.9,
                colsample_bytree=0.9, random_state=77, verbosity=0)
    base.update(params)
    return XGBRegressor(**base)


# ───────────────────────── ML puntual + conformal ────────────────────────────
def make_boost_conformal(
    series: pd.Series,
    frame: pd.DataFrame | None = None,
    target: str | None = None,
    backend: str = "lightgbm",
    params: dict | None = None,
    cal_frac: float = 0.30,
    min_cal: int = 15,
) -> PredictFn:
    """Boosting directo multi-horizonte con intervalo por prediccion conforme.

    Para cada horizonte h: ajusta el punto con todo el entrenamiento y calibra
    el intervalo con los residuos firmados de una cola de calibracion (split
    conforme temporal). El intervalo resultante es multiplicativo y asimetrico,
    coherente con una variable de precio, y su cobertura no depende del residuo
    en muestra que arruinaba a los arboles.
    """
    params = params or {}
    build = _lgb if backend == "lightgbm" else _xgb

    def pf(cut, n_steps, cl):
        s = series.iloc[:cut].astype(float)
        feats = _feature_matrix(s, frame, target)
        last_price = float(s.iloc[-1])
        last_feat = feats.iloc[[-1]].values
        alpha = 1 - cl

        means, lowers, uppers = [], [], []
        for h in range(1, n_steps + 1):
            target_ret = np.log(s.shift(-h) / s)
            data = feats.copy()
            data["__y__"] = target_ret
            data = data.dropna()
            X = data.drop(columns="__y__").values
            y = data["__y__"].values
            if len(y) < min_cal + 8:
                means.append(last_price); lowers.append(np.nan); uppers.append(np.nan)
                continue

            n_cal = max(min_cal, int(len(y) * cal_frac))
            n_cal = min(n_cal, len(y) - 8)
            X_fit, y_fit = X[:-n_cal], y[:-n_cal]
            X_cal, y_cal = X[-n_cal:], y[-n_cal:]

            cal_model = build(params).fit(X_fit, y_fit)
            resid = y_cal - cal_model.predict(X_cal)        # residuos fuera de muestra
            q_lo = np.quantile(resid, alpha / 2)
            q_hi = np.quantile(resid, 1 - alpha / 2)

            full_model = build(params).fit(X, y)            # punto con todo el historial
            pred_ret = float(full_model.predict(last_feat)[0])
            means.append(last_price * np.exp(pred_ret))
            lowers.append(last_price * np.exp(pred_ret + q_lo))
            uppers.append(last_price * np.exp(pred_ret + q_hi))

        return np.array(means), np.array(lowers), np.array(uppers)
    return pf


# ───────────────────────── ML solo-punto (para busqueda rapida) ──────────────
def make_boost_point(
    series: pd.Series,
    frame: pd.DataFrame | None = None,
    target: str | None = None,
    backend: str = "lightgbm",
    params: dict | None = None,
) -> PredictFn:
    """Boosting directo multi-horizonte, solo punto (intervalo nan).

    Una sola fit por horizonte. Sirve para la busqueda de hiperparametros, donde
    importa el MAPE y el intervalo se evalua despues con la variante conforme.
    """
    params = params or {}
    build = _lgb if backend == "lightgbm" else _xgb

    def pf(cut, n_steps, cl):
        s = series.iloc[:cut].astype(float)
        feats = _feature_matrix(s, frame, target)
        last_feat = feats.iloc[[-1]].values
        last_price = float(s.iloc[-1])
        nan = np.full(n_steps, np.nan)
        means = []
        for h in range(1, n_steps + 1):
            target_ret = np.log(s.shift(-h) / s)
            data = feats.copy()
            data["__y__"] = target_ret
            data = data.dropna()
            X = data.drop(columns="__y__").values
            y = data["__y__"].values
            if len(y) < 12:
                means.append(last_price); continue
            pred_ret = float(build(params).fit(X, y).predict(last_feat)[0])
            means.append(last_price * np.exp(pred_ret))
        return np.array(means), nan, nan
    return pf


# ───────────────────────── ML cuantil (perdida pinball) ──────────────────────
def make_boost_quantile(
    series: pd.Series,
    frame: pd.DataFrame | None = None,
    target: str | None = None,
    params: dict | None = None,
) -> PredictFn:
    """Boosting con perdida cuantil: predice los cuantiles 5/50/95 directamente.

    Tres modelos por horizonte (alpha = 0.05, 0.50, 0.95) sobre el retorno log.
    La mediana da el punto; los extremos, el intervalo. Es la forma nativa de
    que un arbol entregue incertidumbre en vez de un valor puntual.
    """
    from lightgbm import LGBMRegressor
    params = params or {}

    def _q(alpha):
        base = dict(objective="quantile", alpha=alpha, n_estimators=300,
                    num_leaves=15, max_depth=4, learning_rate=0.05,
                    min_child_samples=5, subsample=0.9, colsample_bytree=0.9,
                    random_state=77, verbose=-1)
        base.update(params)
        return LGBMRegressor(**base)

    def pf(cut, n_steps, cl):
        s = series.iloc[:cut].astype(float)
        feats = _feature_matrix(s, frame, target)
        last_price = float(s.iloc[-1])
        last_feat = feats.iloc[[-1]].values
        a = 1 - cl
        qlo, qhi = a / 2, 1 - a / 2

        means, lowers, uppers = [], [], []
        for h in range(1, n_steps + 1):
            target_ret = np.log(s.shift(-h) / s)
            data = feats.copy()
            data["__y__"] = target_ret
            data = data.dropna()
            X = data.drop(columns="__y__").values
            y = data["__y__"].values
            if len(y) < 12:
                means.append(last_price); lowers.append(np.nan); uppers.append(np.nan)
                continue

            r_med = float(_q(0.50).fit(X, y).predict(last_feat)[0])
            r_lo = float(_q(qlo).fit(X, y).predict(last_feat)[0])
            r_hi = float(_q(qhi).fit(X, y).predict(last_feat)[0])
            lo, hi = sorted([r_lo, r_hi])  # garantiza orden de cuantiles
            means.append(last_price * np.exp(r_med))
            lowers.append(last_price * np.exp(lo))
            uppers.append(last_price * np.exp(hi))
        return np.array(means), np.array(lowers), np.array(uppers)
    return pf


# ═══════════════ Mejoras aprendidas de la literatura (literatura/) ════════════
# Singular Spectrum Analysis (Hassani; aplicado a commodities en 3.pdf) y volatilidad
# condicional tipo GARCH/EWMA para el intervalo (Ahmar et al. 1-s2.0-...; Bank of
# Canada wp06-14). La idea: SSA da un punto suave y NO plano al separar senal de
# ruido; la volatilidad condicional da un intervalo que se ensancha en epocas
# turbulentas, mejorando CRPS y Winkler.

def _ssa_forecast_log(x_log: np.ndarray, L: int, r: int, h: int):
    """SSA sobre la serie en logaritmo: descompone, reconstruye las r componentes
    lideres (senal) y proyecta h pasos con la relacion de recurrencia lineal (LRR).
    Devuelve (senal_reconstruida, pronostico_h)."""
    N = len(x_log)
    L = max(2, min(L, N // 2))
    K = N - L + 1
    # Matriz trayectoria (Hankel) L x K
    X = np.column_stack([x_log[i:i + L] for i in range(K)])
    U, S, Vt = np.linalg.svd(X, full_matrices=False)
    r = max(1, min(r, len(S)))
    # Reconstruccion de las r componentes lideres + promediado diagonal
    Xr = sum(S[i] * np.outer(U[:, i], Vt[i, :]) for i in range(r))
    signal = np.array([np.mean(np.diag(Xr[:, ::-1], K - 1 - s)) for s in range(N)])
    # LRR para el pronostico recurrente
    Ur = U[:, :r]
    pi = Ur[-1, :]
    nu2 = float(np.sum(pi ** 2))
    ext = list(signal)
    if nu2 < 0.999:
        R = (Ur[:-1, :] @ pi) / (1.0 - nu2)        # longitud L-1
        for _ in range(h):
            window = np.array(ext[-(L - 1):])
            ext.append(float(np.dot(R, window)))
        fc = np.array(ext[N:N + h])
    else:
        fc = np.full(h, signal[-1])                 # respaldo: ultimo nivel de la senal
    return signal, fc


def make_ssa(series: pd.Series, L: int = 24, r: int = 4) -> PredictFn:
    """Pronostico por Analisis Espectral Singular sobre el logaritmo.
    Punto no plano (senal sin ruido); intervalo gaussiano a partir de la
    dispersion del residuo de reconstruccion, ensanchado con la raiz del paso."""
    from scipy import stats

    def pf(cut, n_steps, cl):
        s = series.iloc[:cut].dropna().astype(float)
        xlog = np.log(s.values)
        signal, fc_log = _ssa_forecast_log(xlog, L, r, n_steps)
        resid = xlog - signal
        sd = float(np.std(resid, ddof=1)) if len(resid) > 2 else 0.0
        z = float(stats.norm.ppf(1 - (1 - cl) / 2))
        steps = np.arange(1, n_steps + 1)
        widen = sd * np.sqrt(steps)
        mean = np.exp(fc_log)
        return mean, np.exp(fc_log - z * widen), np.exp(fc_log + z * widen)
    return pf


def _garch11_sigma2_path(returns: np.ndarray, h: int) -> np.ndarray:
    """Ajusta GARCH(1,1) por maxima verosimilitud gaussiana y devuelve la
    trayectoria de varianza condicional pronosticada h pasos. Respaldo EWMA
    (RiskMetrics, lambda=0.94) si la optimizacion no converge."""
    from scipy.optimize import minimize

    r = returns - returns.mean()
    var0 = max(float(np.var(r)), 1e-10)

    def nll(theta):
        omega, alpha, beta = theta
        if omega <= 0 or alpha < 0 or beta < 0 or alpha + beta >= 0.999:
            return 1e10
        s2 = np.empty(len(r)); s2[0] = var0
        for t in range(1, len(r)):
            s2[t] = omega + alpha * r[t - 1] ** 2 + beta * s2[t - 1]
        s2 = np.maximum(s2, 1e-12)
        return 0.5 * np.sum(np.log(s2) + r ** 2 / s2)

    fitted = None
    try:
        res = minimize(nll, [var0 * 0.1, 0.08, 0.9], method="L-BFGS-B",
                       bounds=[(1e-10, None), (0, 0.5), (0, 0.98)])
        if res.success or np.isfinite(res.fun):
            fitted = res.x
    except Exception:
        fitted = None

    if fitted is None:
        lam = 0.94
        s2 = var0
        for t in range(1, len(r)):
            s2 = lam * s2 + (1 - lam) * r[t - 1] ** 2
        return np.full(h, s2)

    omega, alpha, beta = fitted
    s2 = var0
    for t in range(1, len(r)):
        s2 = omega + alpha * r[t - 1] ** 2 + beta * s2
    uncond = omega / max(1 - alpha - beta, 1e-6)
    path = []
    s2_next = omega + alpha * r[-1] ** 2 + beta * s2
    for k in range(h):
        path.append(uncond + (alpha + beta) ** k * (s2_next - uncond))
    return np.array(path)


def make_var_garch(series: pd.Series, frame: pd.DataFrame, target: str) -> PredictFn:
    """Punto del VAR multivariado (no plano) con intervalo de volatilidad
    condicional GARCH(1,1) sobre los retornos del objetivo. El ancho del intervalo
    responde a la turbulencia reciente en vez de ser constante."""
    from src.models.var_model import VarModel
    from scipy import stats

    def pf(cut, n_steps, cl):
        s = series.iloc[:cut].dropna().astype(float)
        m = VarModel(target=target, frame=frame).fit(s)
        fc = m.predict(n_steps, cl)
        mean = fc["mean"].values
        ret = np.diff(np.log(s.values))
        s2_path = _garch11_sigma2_path(ret, n_steps)
        cum_sigma = np.sqrt(np.cumsum(s2_path))      # vol del retorno acumulado
        z = float(stats.norm.ppf(1 - (1 - cl) / 2))
        last = float(s.iloc[-1])
        # ancla el intervalo en el punto del VAR usando el retorno log implicito
        ret_log = np.log(np.maximum(mean, 1e-9) / last)
        lower = last * np.exp(ret_log - z * cum_sigma)
        upper = last * np.exp(ret_log + z * cum_sigma)
        return mean, lower, upper
    return pf
