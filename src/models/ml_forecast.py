"""Pronóstico univariado con boosting sobre características técnicas.

Los modelos de árboles no entienden el tiempo ni extrapolan tendencias, así
que el diseño se apoya en dos decisiones que toma prestadas del análisis
técnico de mercados. Primero, en lugar de predecir el precio en niveles, se
predice el retorno logarítmico acumulado hasta el horizonte, una magnitud
acotada que el modelo sí puede aprender. Segundo, la serie se enriquece con
indicadores que resumen tendencia, momentum, volatilidad y posición relativa,
como medias móviles, RSI y bandas de Bollinger.

El pronóstico es directo y multi-horizonte. Para cada paso futuro se entrena
un modelo separado cuyo objetivo es el retorno entre el origen y ese paso.
Todas las características se calculan con información disponible en el origen,
de modo que la predicción a tres meses nunca usa datos que no existirían al
momento de decidir. Esto elimina la fuga de información por construcción.

LightGBM y XGBoost se exponen como estrategias delgadas que solo cambian el
motor de regresión, para que el patrón Strategy del pipeline pueda
intercambiarlos sin tocar nada más.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

from src.logger import get_logger
from src.models.base import BaseForecastModel

logger = get_logger(__name__)

_DEFAULT_MAX_HORIZON = 3
_MIN_TRAIN_ROWS = 10


def _build_regressor(backend: str, random_state: int, params: dict):
    """Crea el regresor del motor pedido con hiperparámetros conservadores.

    Las series mensuales son cortas, así que se usan modelos pequeños y
    regularizados para contener el sobreajuste. Los valores por defecto se
    pueden sobreescribir desde la configuración.
    """
    if backend == "lightgbm":
        from lightgbm import LGBMRegressor

        defaults = dict(
            n_estimators=300, num_leaves=15, max_depth=4, learning_rate=0.05,
            min_child_samples=5, subsample=0.9, colsample_bytree=0.9,
            random_state=random_state, verbose=-1,
        )
        defaults.update(params)
        return LGBMRegressor(**defaults)

    if backend == "xgboost":
        from xgboost import XGBRegressor

        defaults = dict(
            n_estimators=300, max_depth=3, learning_rate=0.05, subsample=0.9,
            colsample_bytree=0.9, random_state=random_state, verbosity=0,
        )
        defaults.update(params)
        return XGBRegressor(**defaults)

    if backend == "sklearn":
        from sklearn.ensemble import HistGradientBoostingRegressor

        defaults = dict(max_iter=300, max_depth=3, learning_rate=0.05, random_state=random_state)
        defaults.update(params)
        return HistGradientBoostingRegressor(**defaults)

    raise ValueError(f"Motor de boosting no soportado: {backend}")


def make_technical_features(price: pd.Series) -> pd.DataFrame:
    """Construye indicadores técnicos a partir del precio.

    Reúne retornos rezagados, razones frente a medias móviles simples y
    exponenciales, momentum a varios horizontes, volatilidad reciente, RSI y
    la posición dentro de las bandas de Bollinger. Cada característica en la
    fila t depende solo de precios hasta t, lo que la hace válida como
    predictor sin fuga.

    Args:
        price: Serie de precios con índice temporal.

    Returns:
        DataFrame de características alineado al índice de price.
    """
    p = price.astype(float)
    ret = np.log(p / p.shift(1))

    f = pd.DataFrame(index=p.index)
    f["ret1"] = ret
    f["ret3"] = np.log(p / p.shift(3))
    for k in (1, 2, 3):
        f[f"lag_ret_{k}"] = ret.shift(k)
    for k in (3, 6, 12):
        f[f"sma_ratio_{k}"] = p / p.rolling(k).mean() - 1.0
        f[f"mom_{k}"] = p / p.shift(k) - 1.0
    for k in (3, 6):
        f[f"vol_{k}"] = ret.rolling(k).std()
    for k in (6, 12):
        f[f"ema_ratio_{k}"] = p / p.ewm(span=k, adjust=False).mean() - 1.0
        delta = p.diff()
        gain = delta.clip(lower=0).rolling(k).mean()
        loss = (-delta.clip(upper=0)).rolling(k).mean()
        rs = gain / loss.replace(0, np.nan)
        f[f"rsi_{k}"] = 100 - 100 / (1 + rs)
    sma12 = p.rolling(12).mean()
    std12 = p.rolling(12).std()
    f["boll_z"] = (p - sma12) / std12
    return f


class LagBoostingModel(BaseForecastModel):
    """Boosting directo multi-horizonte sobre características técnicas.

    Entrena un regresor por paso futuro hasta max_horizon. Cada uno predice el
    retorno logarítmico acumulado desde el origen, que luego se reexpresa a un
    nivel de precio. Los intervalos provienen de la dispersión de los residuos
    de cada horizonte, por lo que se ensanchan de forma natural a medida que la
    predicción se aleja.
    """

    def __init__(
        self,
        backend: str = "lightgbm",
        max_horizon: int = _DEFAULT_MAX_HORIZON,
        random_state: int = 77,
        **params,
    ) -> None:
        self.backend = backend
        self.max_horizon = max_horizon
        self.random_state = random_state
        self.params = params
        self._series: pd.Series | None = None
        self._features: pd.DataFrame | None = None
        self._models: dict[int, object] = {}
        self._resid_std: dict[int, float] = {}

    def fit(self, series: pd.Series) -> "LagBoostingModel":
        """Entrena un modelo directo por cada horizonte hasta max_horizon.

        Args:
            series: Serie mensual de precios sin NaN.

        Returns:
            La misma instancia, para permitir encadenamiento.
        """
        series = series.dropna().astype(float)
        self._series = series
        self._features = self._build_features(series)
        self._models, self._resid_std = {}, {}

        for h in range(1, self.max_horizon + 1):
            self._train_horizon(h)

        logger.info(
            "%s ajustado para '%s'  horizontes=%d  caracteristicas=%d",
            self.backend,
            series.name or "serie",
            len(self._models),
            self._features.shape[1],
        )
        return self

    def _build_features(self, series: pd.Series) -> pd.DataFrame:
        """Construye la matriz de características del modelo.

        La versión univariada usa solo la historia de la propia serie. Las
        subclases multivariadas amplían este método para incorporar señales de
        otras series.
        """
        return make_technical_features(series)

    def _train_horizon(self, h: int) -> None:
        """Entrena el regresor del paso h sobre el retorno acumulado a h."""
        p = self._series
        target = np.log(p.shift(-h) / p)
        data = self._features.copy()
        data["__y__"] = target
        data = data.dropna()

        if len(data) < _MIN_TRAIN_ROWS:
            # Sin historia suficiente se recurre a la hipótesis de caminata
            # aleatoria, equivalente a un retorno esperado nulo.
            self._models[h] = None
            base = target.dropna()
            self._resid_std[h] = float(base.std(ddof=1)) if len(base) > 1 else 0.0
            return

        X = data.drop(columns="__y__").values
        y = data["__y__"].values
        model = _build_regressor(self.backend, self.random_state, self.params)
        model.fit(X, y)
        resid = y - model.predict(X)
        self._models[h] = model
        self._resid_std[h] = float(np.std(resid, ddof=1)) if len(resid) > 1 else 0.0

    def predict(self, horizon: int, confidence_level: float) -> pd.DataFrame:
        """Proyecta el horizonte pedido reexpresando el retorno a precio.

        Args:
            horizon: Número de pasos (meses) a proyectar.
            confidence_level: Nivel de confianza para los intervalos.

        Returns:
            DataFrame con columnas mean, lower y upper indexado por fecha.
        """
        if self._series is None or self._features is None:
            raise RuntimeError("Llame a fit() antes de predict().")

        for h in range(1, horizon + 1):
            if h not in self._models:
                self._train_horizon(h)

        z = float(stats.norm.ppf(1 - (1 - confidence_level) / 2))
        last_price = float(self._series.iloc[-1])
        last_feat = self._features.iloc[[-1]].values

        means, lowers, uppers = [], [], []
        for h in range(1, horizon + 1):
            model = self._models.get(h)
            pred_ret = 0.0 if model is None else float(model.predict(last_feat)[0])
            sd = self._resid_std.get(h, 0.0)
            means.append(last_price * np.exp(pred_ret))
            lowers.append(last_price * np.exp(pred_ret - z * sd))
            uppers.append(last_price * np.exp(pred_ret + z * sd))

        index = _future_index(self._series, horizon)
        return pd.DataFrame({"mean": means, "lower": lowers, "upper": uppers}, index=index)


def _future_index(series: pd.Series, horizon: int) -> pd.DatetimeIndex:
    """Construye el índice de fechas futuras respetando la frecuencia mensual."""
    freq = series.index.freq or pd.infer_freq(series.index) or "MS"
    last = series.index[-1]
    return pd.date_range(start=last, periods=horizon + 1, freq=freq)[1:]
