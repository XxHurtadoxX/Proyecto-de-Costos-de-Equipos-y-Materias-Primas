"""Orquestador del agente conversacional.

Implementa un ciclo ReAct simplificado: el modelo de lenguaje decide si
necesita usar una herramienta, la ejecuta, incorpora el resultado al
contexto y genera la respuesta final. La memoria de la conversación se
mantiene en la lista history para que el agente pueda responder en contexto
a preguntas de seguimiento.

La diferencia fundamental con un modelo predictivo convencional es la
autonomía: el agente decide por sí mismo qué herramienta invocar y cuándo
tiene suficiente información para responder, en lugar de ejecutar un flujo
fijo predefinido.
"""
from __future__ import annotations

import re

from src.agent.llm import LLMClient
from src.agent.prompts import SYSTEM_PROMPT, TOOL_RESULT_TEMPLATE
from src.agent.tools.base_tool import BaseTool
from src.logger import get_logger

logger = get_logger(__name__)

_MAX_TOOL_CALLS = 5
_TOOL_PATTERN = re.compile(
    r"HERRAMIENTA:\s*(\w+)\s*\nCONSULTA:\s*(.+)", re.IGNORECASE | re.DOTALL
)

# Señales de que el modelo se está rindiendo en vez de usar una herramienta.
_HEDGE_MARKERS = (
    "no puedo", "no tengo", "no dispongo", "necesitaría", "necesito el contexto",
    "necesito contexto", "sin ese contexto", "sin el contexto", "no se pudo",
    "lamento no", "no es posible obtener", "no cuento con", "no tengo acceso",
)
_FORCE_TOOL_HINT = (
    "No respondas que no tienes información ni que necesitarías el contexto del "
    "mercado. Usa ahora mismo la herramienta correspondiente (buscar_mercado para "
    "contexto externo, consultar_resultados para cifras) en el formato HERRAMIENTA/"
    "CONSULTA para obtener lo que falta, y luego responde."
)


class Agent:
    """Agente con herramientas y memoria de conversación.

    Atributos:
        llm: Cliente del modelo de lenguaje.
        tools: Diccionario de herramientas disponibles, indexadas por nombre.
        history: Historial de mensajes de la sesión actual.
    """

    def __init__(self, llm: LLMClient, tools: list[BaseTool]) -> None:
        self.llm = llm
        self.tools: dict[str, BaseTool] = {t.name: t for t in tools}
        self.history: list[dict] = []
        # Herramientas usadas en el último turno, para mostrar la traza en la UI.
        self.last_used_tools: list[str] = []

    def ask(self, question: str) -> str:
        """Procesa una pregunta y devuelve la respuesta del agente.

        Implementa el ciclo ReAct con hasta _MAX_TOOL_CALLS herramientas por
        turno. Si el modelo indica que necesita una herramienta, la ejecuta
        e incorpora el resultado al contexto. El ciclo termina cuando el
        modelo responde directamente o cuando se alcanza el límite de llamadas.

        Args:
            question: Pregunta del usuario en lenguaje natural.

        Returns:
            Texto de la respuesta del agente.
        """
        self.history.append({"role": "user", "content": question})
        messages = self._build_messages()
        used_tools: set[str] = set()
        forced_once = False

        for _ in range(_MAX_TOOL_CALLS):
            response = self.llm.complete(messages)
            tool_match = _TOOL_PATTERN.search(response)

            if not tool_match:
                # El modelo quiere responder directamente. Pero si se está
                # rindiendo ("necesitaría el contexto del mercado") y aún no ha
                # consultado el mercado, lo empujamos a usar la herramienta una vez.
                if (
                    not forced_once
                    and self._is_hedging(response)
                    and "buscar_mercado" not in used_tools
                ):
                    forced_once = True
                    logger.info("Respuesta evasiva detectada: forzando uso de herramienta.")
                    messages.append({"role": "assistant", "content": response})
                    messages.append({"role": "user", "content": _FORCE_TOOL_HINT})
                    continue

                self.history.append({"role": "assistant", "content": response})
                self.last_used_tools = sorted(used_tools)
                return response

            tool_name = tool_match.group(1).strip()
            tool_query = tool_match.group(2).strip()
            used_tools.add(tool_name)

            tool = self.tools.get(tool_name)
            if tool is None:
                available = ", ".join(self.tools)
                tool_result = (
                    f"Herramienta '{tool_name}' no encontrada. "
                    f"Disponibles: {available}."
                )
                logger.warning("Herramienta solicitada no existe: %s", tool_name)
            else:
                logger.info("Ejecutando herramienta: %s | consulta: %s", tool_name, tool_query)
                try:
                    tool_result = tool.run(tool_query)
                except Exception as exc:
                    tool_result = f"Error al ejecutar la herramienta: {exc}"
                    logger.error("Fallo en herramienta %s: %s", tool_name, exc)

            # Incorporar el resultado al contexto y continuar el ciclo
            tool_message = TOOL_RESULT_TEMPLATE.format(
                tool_name=tool_name, result=tool_result
            )
            messages.append({"role": "assistant", "content": response})
            messages.append({"role": "user", "content": tool_message})

        # Ciclo agotado: pedir respuesta final con lo que hay
        final = self.llm.complete(messages + [
            {"role": "user", "content": "Por favor responde la pregunta original con la información disponible."}
        ])
        self.history.append({"role": "assistant", "content": final})
        self.last_used_tools = sorted(used_tools)
        return final

    def reset(self) -> None:
        """Limpia el historial de la conversación."""
        self.history.clear()

    @staticmethod
    def _is_hedging(text: str) -> bool:
        """Detecta si la respuesta evade en lugar de buscar la información."""
        low = text.lower()
        return any(marker in low for marker in _HEDGE_MARKERS)

    def _build_messages(self) -> list[dict]:
        tools_desc = "\n".join(
            f"- {t.name}: {t.description}" for t in self.tools.values()
        )
        system = SYSTEM_PROMPT + f"\n\nHerramientas disponibles:\n{tools_desc}"
        return [{"role": "system", "content": system}] + self.history
