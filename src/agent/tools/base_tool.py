"""Interfaz comun para las herramientas del agente (patron Strategy).

Cada herramienta declara un nombre, una descripcion y una ejecucion. El
agente decide cual usar segun la pregunta, sin acoplarse a su implementacion.
"""
from __future__ import annotations

from abc import ABC, abstractmethod


class BaseTool(ABC):
    name: str
    description: str

    @abstractmethod
    def run(self, query: str) -> str:
        """Ejecuta la herramienta y devuelve texto util para el modelo."""
