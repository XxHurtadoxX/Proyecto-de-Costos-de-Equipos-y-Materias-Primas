"""Modelo de machine learning multivariado sobre características técnicas.

Es el análogo en aprendizaje automático del VAR clásico. Toma el mejor modelo
ML univariado, que en el backtesting resultó ser LightGBM, y le añade señales
de las otras materias primas además de las propias. Así el árbol puede
aprovechar que el precio de un insumo ayuda a anticipar el de otro, igual que
hace el VAR pero capturando relaciones no lineales.

Las características cruzadas se limitan a un puñado de señales por serie, porque
con una historia mensual corta un conjunto grande de variables sobreajusta de
inmediato. La construcción reutiliza toda la mecánica del modelo univariado de
boosting, incluido el pronóstico directo multi-horizonte sobre retornos
logarítmicos y el control estricto contra la fuga de información.
"""
from __future__ import annotations

import pandas as pd

from src.models.ml_forecast import LagBoostingModel, make_technical_features

_DEFAULT_CROSS = ("ret1", "ret3", "mom_6")


class MultivariateBoostingModel(LagBoostingModel):
    """Boosting con características propias y cruzadas de las demás series.

    Args:
        target: Columna que se quiere pronosticar.
        frame: Marco con todas las series del sistema multivariado.
        backend: Motor de boosting. Por defecto LightGBM, el mejor ML univariado.
        cross_keys: Señales que se toman de cada serie ajena.
        max_horizon: Número de pasos directos que se entrenan.
        random_state: Semilla para reproducibilidad.
    """

    def __init__(
        self,
        target: str,
        frame: pd.DataFrame,
        backend: str = "lightgbm",
        cross_keys: tuple[str, ...] = _DEFAULT_CROSS,
        max_horizon: int = 3,
        random_state: int = 77,
        **params,
    ) -> None:
        super().__init__(
            backend=backend,
            max_horizon=max_horizon,
            random_state=random_state,
            **params,
        )
        self.target = target
        self.frame = frame
        self.cross_keys = cross_keys

    def _build_features(self, series: pd.Series) -> pd.DataFrame:
        """Une las características propias con un subconjunto de las ajenas.

        El marco se alinea al índice de la serie de entrenamiento, de modo que
        las señales cruzadas solo usan información disponible en el origen y no
        introducen fuga durante el backtesting.
        """
        features = make_technical_features(series)

        context = self.frame.loc[series.index]
        for other in self.frame.columns:
            if other == self.target:
                continue
            other_feats = make_technical_features(context[other])
            short = other.replace("Price_", "")
            for key in self.cross_keys:
                if key in other_feats.columns:
                    features[f"{short}_{key}"] = other_feats[key]
        return features
