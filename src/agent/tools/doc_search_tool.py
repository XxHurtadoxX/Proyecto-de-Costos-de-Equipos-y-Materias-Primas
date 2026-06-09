"""Herramienta de recuperación sobre el informe técnico (RAG ligero).

Las otras herramientas exponen cifras y cálculos, pero no el razonamiento
metodológico. Cuando el evaluador pregunta el porqué de una decisión, por
ejemplo por qué se usó cointegración, por qué un horizonte de tres meses o por
qué se descartó el modelo de aprendizaje automático, la respuesta vive en la
prosa del informe. Esta herramienta indexa el informe por secciones y recupera
los pasajes más relevantes para la pregunta, de modo que el agente fundamenta
su respuesta en el documento y no en su memoria.

La recuperación usa TF-IDF y similitud coseno sobre las secciones del informe.
Es deliberadamente ligera: con un documento de este tamaño no hace falta una
base vectorial, y un índice en memoria es instantáneo y reproducible.
"""
from __future__ import annotations

import re
from pathlib import Path

from src.agent.tools.base_tool import BaseTool
from src.logger import get_logger

logger = get_logger(__name__)

# Palabras vacías frecuentes en español; mejoran la relevancia del TF-IDF.
_STOPWORDS = [
    "de", "la", "que", "el", "en", "y", "a", "los", "del", "se", "las", "por",
    "un", "para", "con", "no", "una", "su", "al", "lo", "como", "más", "pero",
    "sus", "le", "ya", "o", "este", "sí", "porque", "esta", "entre", "cuando",
    "muy", "sin", "sobre", "también", "me", "hasta", "hay", "donde", "han",
    "quien", "están", "estado", "desde", "todo", "nos", "durante", "estados",
    "todos", "uno", "les", "ni", "contra", "otros", "ese", "eso", "ante",
    "ellos", "e", "esto", "mí", "antes", "algunos", "qué", "unos", "yo", "otro",
    "otras", "otra", "él", "tanto", "esa", "estos", "mucho", "quienes", "nada",
    "muchos", "cual", "poco", "ella", "estar", "estas", "algunas", "algo",
    "nosotros", "es", "son", "fue", "ser", "cada", "si",
]


class DocSearchTool(BaseTool):
    name = "consultar_metodologia"
    description = (
        "Recupera del informe técnico la explicación del porqué de las decisiones "
        "metodológicas: cointegración, elección y descarte de modelos, horizonte de "
        "pronóstico, supuestos, imputación de datos, validación y cuantificación de "
        "la incertidumbre. Úsala para preguntas de '¿por qué...?' o '¿cómo decidiste...?' "
        "sobre el método, no para cifras puntuales."
    )

    def __init__(self, report_path: str | Path) -> None:
        self._path = Path(report_path)
        self._titles: list[str] = []
        self._sections: list[str] = []
        self._vectorizer = None
        self._matrix = None
        self._build_index()

    def _build_index(self) -> None:
        if not self._path.exists():
            logger.warning("Informe no encontrado en %s. RAG deshabilitado.", self._path)
            return
        text = self._path.read_text(encoding="utf-8")
        self._titles, self._sections = _split_sections(text)
        if not self._sections:
            return
        try:
            from sklearn.feature_extraction.text import TfidfVectorizer

            self._vectorizer = TfidfVectorizer(stop_words=_STOPWORDS, ngram_range=(1, 2))
            self._matrix = self._vectorizer.fit_transform(self._sections)
            logger.info("Índice del informe construido: %d secciones.", len(self._sections))
        except Exception as exc:
            logger.warning("No se pudo construir el índice TF-IDF (%s).", exc)
            self._vectorizer = None

    def run(self, query: str, top_k: int = 2) -> str:
        """Devuelve las secciones del informe más relevantes para la pregunta."""
        if not self._sections:
            return "El informe técnico no está disponible para consulta."

        if self._vectorizer is None or self._matrix is None:
            idx = _keyword_fallback(query, self._sections)
        else:
            from sklearn.metrics.pairwise import cosine_similarity

            qv = self._vectorizer.transform([query])
            scores = cosine_similarity(qv, self._matrix)[0]
            idx = scores.argsort()[::-1][:top_k]
            idx = [int(i) for i in idx if scores[i] > 0.0]
            if not idx:
                idx = _keyword_fallback(query, self._sections)

        if not idx:
            return (
                "No encontré un pasaje específico en el informe para esa consulta. "
                "Reformula la pregunta sobre la metodología, los supuestos o la validación."
            )

        bloques = []
        for i in idx[:top_k]:
            cuerpo = self._sections[i].strip()
            if len(cuerpo) > 1500:
                cuerpo = cuerpo[:1500].rsplit(". ", 1)[0] + "."
            bloques.append(f"[Sección: {self._titles[i]}]\n{cuerpo}")
        return "=== Extractos del informe técnico ===\n\n" + "\n\n".join(bloques)


def _split_sections(text: str) -> tuple[list[str], list[str]]:
    """Divide el informe por encabezados '## ' en (títulos, cuerpos)."""
    titles: list[str] = []
    sections: list[str] = []
    current_title = "Introducción"
    buffer: list[str] = []
    for line in text.splitlines():
        m = re.match(r"^##\s+(.*)", line)
        if m:
            if buffer:
                titles.append(current_title)
                sections.append("\n".join(buffer).strip())
                buffer = []
            current_title = m.group(1).strip()
        else:
            buffer.append(line)
    if buffer:
        titles.append(current_title)
        sections.append("\n".join(buffer).strip())
    # Filtra secciones casi vacías (separadores, imágenes sueltas)
    pares = [(t, s) for t, s in zip(titles, sections) if len(s) > 80]
    if not pares:
        return titles, sections
    return [t for t, _ in pares], [s for _, s in pares]


def _keyword_fallback(query: str, sections: list[str]) -> list[int]:
    """Recuperación por coincidencia de términos si TF-IDF no está disponible."""
    terms = [w for w in re.findall(r"\w+", query.lower()) if len(w) > 3]
    scores = []
    for i, sec in enumerate(sections):
        low = sec.lower()
        scores.append((sum(low.count(t) for t in terms), i))
    scores.sort(reverse=True)
    return [i for s, i in scores[:2] if s > 0]
