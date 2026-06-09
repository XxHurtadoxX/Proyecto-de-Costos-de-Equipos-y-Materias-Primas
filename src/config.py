"""Carga y validacion de la configuracion del proyecto.

Centraliza todos los parametros en un unico objeto tipado. Usar Pydantic
obliga a que la configuracion sea valida antes de ejecutar nada, lo que
evita errores silenciosos por rutas mal escritas o tipos equivocados.
"""
from __future__ import annotations

from pathlib import Path

import yaml
from pydantic import BaseModel, Field


class Paths(BaseModel):
    raw: Path
    processed: Path
    models: Path
    figures: Path


class ForecastConfig(BaseModel):
    horizon_months: int = Field(gt=0)
    # Horizonte del pronóstico diario (en días hábiles). Sirve para las gráficas
    # interactivas de corto plazo; el pronóstico de planeación sigue siendo mensual.
    horizon_days: int = Field(default=66, gt=0)
    frequency: str = "MS"
    confidence_level: float = Field(gt=0, lt=1)


class ModelConfig(BaseModel):
    strategy: str = "sarima"
    params: dict = Field(default_factory=dict)
    # Estrategia específica por materia prima. Si una columna no aparece aquí
    # se usa 'strategy' como modelo por defecto.
    per_material: dict = Field(default_factory=dict)
    # Estrategia para el pronóstico diario de corto plazo. El horizonte diario y
    # el mensual responden a necesidades distintas: el mensual admite estabilidad
    # (planeación presupuestal a tres meses), mientras que el diario debe mostrar
    # dinámica de corto plazo. Si se deja en None se reutiliza 'strategy'.
    daily_strategy: str | None = None
    daily_params: dict = Field(default_factory=dict)


class AgentConfig(BaseModel):
    llm_provider: str = "openai"
    model_name: str = "gpt-4o-mini"
    max_retries: int = 4


class AppConfig(BaseModel):
    random_seed: int = 42
    paths: Paths
    forecast: ForecastConfig
    model: ModelConfig
    agent: AgentConfig


def load_config(path: str | Path = "config/config.yaml") -> AppConfig:
    """Lee el YAML de configuracion y lo valida contra el esquema tipado.

    Args:
        path: Ruta al archivo de configuracion.

    Returns:
        Configuracion validada lista para usar en el pipeline.
    """
    with open(path, "r", encoding="utf-8") as handle:
        raw = yaml.safe_load(handle)
    return AppConfig(**raw)
