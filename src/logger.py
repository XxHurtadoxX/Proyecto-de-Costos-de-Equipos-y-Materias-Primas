"""Configuracion de logging para todo el proyecto.

En la nube nadie lee los print de consola, se leen los logs centralizados.
Por eso todo el codigo usa este logger en lugar de print, con niveles
adecuados para distinguir informacion de rutina, depuracion y errores.
"""
from __future__ import annotations

import logging
import sys

_FORMAT = "%(asctime)s | %(levelname)-7s | %(name)s | %(message)s"


def get_logger(name: str, level: int = logging.INFO) -> logging.Logger:
    """Devuelve un logger configurado y sin handlers duplicados.

    Args:
        name: Nombre del modulo que solicita el logger.
        level: Nivel minimo de severidad a registrar.
    """
    logger = logging.getLogger(name)
    if not logger.handlers:
        handler = logging.StreamHandler(sys.stdout)
        handler.setFormatter(logging.Formatter(_FORMAT))
        logger.addHandler(handler)
        logger.setLevel(level)
        logger.propagate = False
    return logger
