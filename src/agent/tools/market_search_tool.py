"""Herramienta de búsqueda para enriquecer el análisis con contexto externo.

Recupera contexto de mercado actual sobre precios de materias primas
industriales apoyándose en la búsqueda web de Google a través del modelo
Gemini (grounding). La respuesta llega anclada a fuentes reales y recientes,
lo que permite al agente complementar el pronóstico cuantitativo con señales
cualitativas del mercado sin inventar datos.

La herramienta degrada con elegancia en tres niveles para que el agente nunca
se quede sin información que ofrecer:
  1. Gemini con búsqueda web (Google Search grounding): contexto actual y citado.
  2. Gemini con su conocimiento general: contexto de fondo si la búsqueda falla.
  3. Texto estático con fuentes recomendadas: último recurso si no hay modelo.
"""
from __future__ import annotations

import os

from src.agent.tools.base_tool import BaseTool
from src.logger import get_logger

logger = get_logger(__name__)

_INSTRUCCION = (
    "Eres un analista de mercado de materias primas industriales. A partir de la "
    "consulta, resume en 4-6 frases las tendencias recientes de precios, los "
    "factores de oferta y demanda relevantes y el contexto macroeconómico que "
    "pueda afectar a equipos de construcción. Sé concreto y cuantitativo cuando "
    "haya cifras. Responde en español."
)


class MarketSearchTool(BaseTool):
    name = "buscar_mercado"
    description = (
        "Busca contexto de mercado reciente sobre precios de materias primas "
        "industriales, acero, metales, petróleo o el sector de construcción, "
        "usando búsqueda web en tiempo real. Úsala siempre que la pregunta pida "
        "contexto externo, tendencias actuales, noticias, o para juzgar si un "
        "pronóstico es favorable o desfavorable frente al mercado."
    )

    def __init__(self, model_name: str = "gemini-2.5-flash-lite") -> None:
        self._model_name = model_name
        self._client = self._build_client()

    def _build_client(self):
        api_key = os.getenv("GOOGLE_API", "")
        if not api_key:
            logger.warning("GOOGLE_API no configurada: buscar_mercado operará en modo estático.")
            return None
        try:
            from google import genai
            return genai.Client(api_key=api_key)
        except ImportError:
            logger.warning("Paquete google-genai no instalado: buscar_mercado operará en modo estático.")
            return None

    def run(self, query: str) -> str:
        """Devuelve contexto de mercado, anclado a fuentes web cuando es posible."""
        if self._client is None:
            return self._fallback(query)

        # Nivel 1: búsqueda web real (grounding con Google Search)
        try:
            return self._grounded_search(query)
        except Exception as exc:
            logger.warning("Búsqueda web (grounding) falló: %s. Pruebo conocimiento general.", exc)

        # Nivel 2: conocimiento general del modelo
        try:
            return self._knowledge_only(query)
        except Exception as exc:
            logger.warning("Conocimiento general también falló: %s", exc)

        # Nivel 3: texto estático
        return self._fallback(query)

    # ------------------------------------------------------------------
    def _grounded_search(self, query: str) -> str:
        from google.genai import types

        response = self._client.models.generate_content(
            model=self._model_name,
            contents=f"{_INSTRUCCION}\n\nConsulta: {query}",
            config=types.GenerateContentConfig(
                tools=[types.Tool(google_search=types.GoogleSearch())],
                temperature=0.2,
            ),
        )
        text = (response.text or "").strip()
        if not text:
            raise ValueError("Respuesta vacía del modelo con grounding.")

        sources = self._extract_sources(response)
        bloque = f"=== Contexto de mercado (búsqueda web) para: '{query}' ===\n{text}"
        if sources:
            bloque += "\n\nFuentes:\n" + "\n".join(f"- {s}" for s in sources)
        return bloque

    def _knowledge_only(self, query: str) -> str:
        from google.genai import types

        response = self._client.models.generate_content(
            model=self._model_name,
            contents=(
                f"{_INSTRUCCION}\n\nConsulta: {query}\n\n"
                "Nota: responde con tu conocimiento general del sector; "
                "aclara que es contexto de fondo, no la cotización del día."
            ),
            config=types.GenerateContentConfig(temperature=0.3),
        )
        text = (response.text or "").strip()
        if not text:
            raise ValueError("Respuesta vacía del modelo sin grounding.")
        return (
            f"=== Contexto de mercado (conocimiento general) para: '{query}' ===\n{text}\n\n"
            "(Contexto de fondo del sector, no cotización en tiempo real.)"
        )

    @staticmethod
    def _extract_sources(response) -> list[str]:
        try:
            gm = response.candidates[0].grounding_metadata
            chunks = getattr(gm, "grounding_chunks", None) or []
        except (AttributeError, IndexError):
            return []
        sources: list[str] = []
        for ch in chunks[:4]:
            web = getattr(ch, "web", None)
            if web is None:
                continue
            title = getattr(web, "title", "") or getattr(web, "uri", "")
            if title:
                sources.append(title)
        return sources

    @staticmethod
    def _fallback(query: str) -> str:
        return (
            f"No hay un modelo de lenguaje disponible para buscar contexto en línea sobre "
            f"'{query}'. Como referencia, los precios de materias primas industriales "
            "dependen del petróleo y la energía, las tasas de interés, la actividad "
            "manufacturera global y las tensiones en las cadenas de suministro. Para datos "
            "actualizados conviene consultar Bloomberg, Reuters Commodities o el índice CRB."
        )
