"""Cliente del modelo de lenguaje con reintentos resilientes.

Las APIs de los proveedores de LLM sufren timeouts, límites de tasa y a
veces devuelven formatos inesperados. Cada llamada se envuelve en reintentos
con espera exponencial para que un fallo transitorio no tumbe el agente.
Soporta OpenAI, Anthropic y Google Gemini como proveedores, seleccionables
desde config.
"""
from __future__ import annotations

import os

from tenacity import (
    retry,
    retry_if_exception_type,
    stop_after_attempt,
    wait_exponential,
)

from src.logger import get_logger

logger = get_logger(__name__)

_RETRY_EXCEPTIONS = (Exception,)


class LLMClient:
    """Envoltura mínima sobre el proveedor de modelo configurado.

    Elige la implementación correcta en función del proveedor y aplica
    reintentos automáticos con backoff exponencial ante fallos transitorios.
    Proveedores soportados: openai, anthropic, google.
    """

    def __init__(
        self,
        provider: str = "google",
        model_name: str = "gemini-2.5-flash-lite",
        max_retries: int = 4,
    ) -> None:
        self.provider = provider.lower()
        self.model_name = model_name
        self.max_retries = max_retries
        self._client = self._build_client()

    def _build_client(self):
        if self.provider in ("openai", "groq"):
            try:
                import openai

                if self.provider == "groq":
                    # Groq expone una API compatible con OpenAI. La clave se lee
                    # de GROQ_API (o GROQ_API_KEY) y la URL base es fija.
                    api_key = os.getenv("GROQ_API", "") or os.getenv("GROQ_API_KEY", "")
                    base_url = "https://api.groq.com/openai/v1"
                    key_name = "GROQ_API"
                else:
                    api_key = os.getenv("OPENAI_API_KEY", "")
                    # OPENAI_BASE_URL permite apuntar a cualquier proveedor
                    # compatible (OpenRouter, Together, DeepSeek, Cerebras, etc.).
                    base_url = os.getenv("OPENAI_BASE_URL", "").strip() or None
                    key_name = "OPENAI_API_KEY"

                if not api_key:
                    logger.warning("%s no configurada. El agente operará en modo sin LLM.", key_name)
                    return None

                client = openai.OpenAI(api_key=api_key, base_url=base_url)
                logger.info(
                    "Cliente OpenAI-compatible configurado: proveedor=%s, modelo=%s, base_url=%s",
                    self.provider, self.model_name, base_url or "api.openai.com (por defecto)",
                )
                return client
            except ImportError:
                logger.warning("Paquete openai no instalado.")
                return None

        if self.provider == "anthropic":
            try:
                import anthropic
                api_key = os.getenv("ANTHROPIC_API_KEY", "")
                if not api_key:
                    logger.warning("ANTHROPIC_API_KEY no configurada.")
                    return None
                return anthropic.Anthropic(api_key=api_key)
            except ImportError:
                logger.warning("Paquete anthropic no instalado.")
                return None

        if self.provider == "google":
            try:
                from google import genai
                api_key = os.getenv("GOOGLE_API", "")
                if not api_key:
                    logger.warning("GOOGLE_API no configurada. El agente operará en modo sin LLM.")
                    return None
                client = genai.Client(api_key=api_key)
                logger.info("Google Gemini configurado: modelo=%s", self.model_name)
                return client
            except ImportError:
                logger.warning("Paquete google-genai no instalado.")
                return None

        raise ValueError(
            f"Proveedor '{self.provider}' no soportado. Use 'openai', 'anthropic' o 'google'."
        )

    def complete(self, messages: list[dict]) -> str:
        """Envía la conversación al modelo y devuelve el texto de respuesta.

        Aplica reintentos ante fallos transitorios y degrada con elegancia si
        el servicio se agota: en lugar de propagar la excepción (que tumbaría la
        interfaz), devuelve un mensaje claro para el usuario.

        Args:
            messages: Lista de dicts con 'role' (system/user/assistant) y 'content'.

        Returns:
            Texto de la respuesta del modelo, o un mensaje de degradación.
        """
        if self._client is None:
            return (
                "El agente no tiene acceso a un modelo de lenguaje. "
                "Configure GOOGLE_API (Gemini), OPENAI_API_KEY u ANTHROPIC_API_KEY en .env."
            )

        try:
            return self._complete_with_retries(messages)
        except Exception as exc:
            logger.error("El modelo falló tras los reintentos: %s", exc)
            return self._degraded_message(exc)

    @retry(
        stop=stop_after_attempt(4),
        wait=wait_exponential(multiplier=1, min=2, max=30),
        retry=retry_if_exception_type(Exception),
        reraise=True,
    )
    def _complete_with_retries(self, messages: list[dict]) -> str:
        if self.provider in ("openai", "groq"):
            return self._complete_openai(messages)
        if self.provider == "google":
            return self._complete_google(messages)
        return self._complete_anthropic(messages)

    @staticmethod
    def _degraded_message(exc: Exception) -> str:
        text = str(exc).lower()
        if "429" in text or "resource_exhausted" in text or "quota" in text:
            return (
                "El servicio de IA alcanzó temporalmente su límite de cuota. "
                "Espera un momento y vuelve a intentarlo, o revisa el plan de la API "
                "(el nivel gratuito de Gemini limita las solicitudes por día)."
            )
        return (
            "No se pudo obtener respuesta del modelo en este momento. "
            "Verifica la conexión y la clave de API, y vuelve a intentarlo."
        )

    def _complete_openai(self, messages: list[dict]) -> str:
        response = self._client.chat.completions.create(
            model=self.model_name,
            messages=messages,
            temperature=0.2,
            max_tokens=1024,
        )
        text = response.choices[0].message.content or ""
        usage = getattr(response, "usage", None)
        if usage is not None:
            logger.debug("LLM: %s tokens usados", getattr(usage, "total_tokens", "?"))
        return text.strip()

    def _complete_anthropic(self, messages: list[dict]) -> str:
        system_msg = ""
        user_messages = []
        for m in messages:
            if m["role"] == "system":
                system_msg = m["content"]
            else:
                user_messages.append(m)

        response = self._client.messages.create(
            model=self.model_name,
            max_tokens=1024,
            system=system_msg,
            messages=user_messages,
        )
        return response.content[0].text.strip()

    def _complete_google(self, messages: list[dict]) -> str:
        from google.genai import types

        system_msg = ""
        contents: list = []
        for m in messages:
            if m["role"] == "system":
                system_msg = m["content"]
            else:
                role = "model" if m["role"] == "assistant" else "user"
                contents.append(
                    types.Content(role=role, parts=[types.Part(text=m["content"])])
                )

        if not contents:
            return ""

        config = types.GenerateContentConfig(
            system_instruction=system_msg if system_msg else None,
            temperature=0.2,
            max_output_tokens=1024,
        )
        response = self._client.models.generate_content(
            model=self.model_name,
            contents=contents,
            config=config,
        )
        text = response.text or ""
        logger.debug("Google Gemini: respuesta recibida (%d chars)", len(text))
        return text.strip()
