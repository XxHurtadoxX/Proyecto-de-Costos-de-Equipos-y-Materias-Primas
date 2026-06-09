"""Interfaz conversacional del agente sobre los resultados del modelo.

Permite al evaluador hacer preguntas en lenguaje natural sobre la relación
estructural, el pronóstico de costos y el contexto de mercado. El agente
decide qué herramienta invocar según la pregunta y mantiene la memoria de
la conversación dentro de la sesión.
"""
from __future__ import annotations

import sys
import json
from pathlib import Path

# Garantiza que el raíz del proyecto esté en sys.path al correr con streamlit run app/...
sys.path.insert(0, str(Path(__file__).parent.parent))

import pandas as pd
import streamlit as st

# ── Configuración de página ──────────────────────────────────────────────────
st.set_page_config(
    page_title="Agente de costos de equipos",
    page_icon="🏗️",
    layout="wide",
)

# ── Constantes de rutas ──────────────────────────────────────────────────────
ROOT = Path(__file__).parent.parent
MODELS_DIR = ROOT / "models"
PROCESSED_DIR = ROOT / "data" / "processed"
CONFIG_PATH = ROOT / "config" / "config.yaml"


# ── Inicialización del agente (una sola vez por sesión) ──────────────────────
@st.cache_resource(show_spinner="Inicializando agente...")
def get_agent():
    from dotenv import load_dotenv

    load_dotenv(ROOT / ".env")

    from src.config import load_config
    from src.agent.agent import Agent
    from src.agent.llm import LLMClient
    from src.agent.tools.doc_search_tool import DocSearchTool
    from src.agent.tools.market_search_tool import MarketSearchTool
    from src.agent.tools.results_tool import ResultsTool
    from src.agent.tools.scenario_tool import ScenarioTool

    cfg = load_config(CONFIG_PATH)
    llm = LLMClient(
        provider=cfg.agent.llm_provider,
        model_name=cfg.agent.model_name,
        max_retries=cfg.agent.max_retries,
    )
    import os

    # La búsqueda de mercado usa el grounding de Gemini (función propia de
    # Google), independiente del proveedor del agente principal. Su modelo se
    # configura por separado con MARKET_MODEL (por defecto gemini-2.5-flash-lite).
    market_model = os.getenv("MARKET_MODEL", "gemini-2.5-flash-lite")
    tools = [
        ResultsTool(MODELS_DIR, PROCESSED_DIR),
        MarketSearchTool(model_name=market_model),
        ScenarioTool(MODELS_DIR, endpoint_url=os.getenv("PREDICT_ENDPOINT")),
        DocSearchTool(ROOT / "reports" / "informe.md"),
    ]
    return Agent(llm=llm, tools=tools)


# ── Carga de artefactos para el panel lateral ────────────────────────────────
@st.cache_data
def load_forecast():
    path = MODELS_DIR / "forecast_summary.json"
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


@st.cache_data
def load_weights():
    path = MODELS_DIR / "relationship_weights.json"
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


@st.cache_data
def load_backtest():
    path = MODELS_DIR / "backtest_metrics.json"
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


@st.cache_data
def load_daily_forecast():
    path = MODELS_DIR / "forecast_summary_daily.json"
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


@st.cache_data
def load_history():
    path = PROCESSED_DIR / "series_diarias.csv"
    if not path.exists():
        return None
    return pd.read_csv(path, parse_dates=["Date"], index_col="Date")


# ── Gráficas interactivas de pronóstico ──────────────────────────────────────
# Mapeo de cada serie a su columna histórica, su clave en el JSON de pronóstico
# y la etiqueta del eje. Cubre las cinco series: las tres materias primas y los
# dos equipos, de modo que el evaluador puede graficar cualquier modelo.
SERIES_OPTIONS = {
    "Equipo 1": ("Price_Equipo1", "equipo1", "Costo estimado"),
    "Equipo 2": ("Price_Equipo2", "equipo2", "Costo estimado"),
    "Materia prima X": ("Price_X", "Price_X", "Precio"),
    "Materia prima Y": ("Price_Y", "Price_Y", "Precio"),
    "Materia prima Z": ("Price_Z", "Price_Z", "Precio"),
}


def _simulate_paths(fc: dict, anchor: tuple | None = None, n_paths: int = 18, seed: int = 7) -> pd.DataFrame:
    """Genera trayectorias simuladas coherentes con la banda del pronóstico.

    El pronóstico puntual es suave porque es el valor esperado; la volatilidad
    real del futuro vive en el intervalo. Para hacerla visible se simulan caminos
    aleatorios cuya desviación acumulada en cada paso reproduce el ancho de la
    banda del 90%. Son ilustrativos: muestran futuros plausibles con saltos, no
    predicciones adicionales. El anchor (fecha, valor del último observado) ata
    todas las trayectorias al final del histórico para que no se vean cortadas.
    """
    import numpy as np

    rng = np.random.default_rng(seed)
    dates = pd.to_datetime(fc["dates"])
    mean = np.asarray(fc["mean"], dtype=float)
    upper = np.asarray(fc["upper"], dtype=float)
    h = len(mean)

    # Desviación implícita en la banda (z=1.645 para el 90%) y su incremento por paso.
    sigma_cum = np.maximum((upper - mean) / 1.645, 1e-9)
    var_inc = np.maximum(np.diff(np.concatenate([[0.0], sigma_cum ** 2])), 0.0)
    std_inc = np.sqrt(var_inc)

    rows = []
    for sim in range(n_paths):
        incr = rng.normal(0.0, 1.0, h) * std_inc
        path = mean + np.cumsum(incr)
        if anchor is not None:
            rows.append({"Date": anchor[0], "value": anchor[1], "sim": sim})
        for d, v in zip(dates, path):
            rows.append({"Date": d, "value": v, "sim": sim})
    return pd.DataFrame(rows)


def _build_forecast_chart(hist: pd.DataFrame, fc: dict, ylabel: str, show_paths: bool = True):
    """Construye una gráfica Altair interactiva: histórico + pronóstico con banda."""
    import altair as alt

    fc_df = pd.DataFrame({
        "Date": pd.to_datetime(fc["dates"]),
        "mean": fc["mean"],
        "lower": fc["lower"],
        "upper": fc["upper"],
    })
    # Puntos reales del pronóstico (sin el ancla), para dibujarlos siempre
    # visibles y con tooltip. El ancla solo sirve para unir la banda al histórico.
    fc_core = fc_df.copy()

    # Conectar el último punto observado con el pronóstico para evitar el hueco
    # visual entre el histórico y la proyección (banda pinzada en el anclaje).
    anchor = None
    hist_valid = hist.dropna()
    if not hist_valid.empty:
        a_date = hist_valid["Date"].iloc[-1]
        a_val = float(hist_valid["value"].iloc[-1])
        anchor = (a_date, a_val)
        fc_df = pd.concat([
            pd.DataFrame({"Date": [a_date], "mean": [a_val], "lower": [a_val], "upper": [a_val]}),
            fc_df,
        ], ignore_index=True)

    # Hover: mark_point (no mark_rule) da a Altair coordenadas x+y definidas,
    # lo que hace que nearest=True snap sea preciso en 2D. Se aplica sobre
    # el histórico completo donde los puntos son más densos.
    hover = alt.selection_point(
        fields=["Date"], nearest=True, on="pointerover", empty=False, clear="pointerout"
    )

    band = (
        alt.Chart(fc_df)
        .mark_area(opacity=0.20, color="#1565C0")
        .encode(
            x=alt.X("Date:T", title=None),
            y=alt.Y("lower:Q", title=ylabel, scale=alt.Scale(zero=False)),
            y2="upper:Q",
        )
    )
    layers = [band]

    if show_paths:
        paths_df = _simulate_paths(fc, anchor=anchor)
        paths = (
            alt.Chart(paths_df)
            .mark_line(opacity=0.30, strokeWidth=0.7, color="#1565C0")
            .encode(
                x="Date:T",
                y=alt.Y("value:Q", scale=alt.Scale(zero=False)),
                detail="sim:N",
            )
        )
        layers.append(paths)

    line_hist = (
        alt.Chart(hist)
        .mark_line(color="#37474F", strokeWidth=1.4)
        .encode(x="Date:T", y=alt.Y("value:Q", scale=alt.Scale(zero=False)))
    )
    line_fc = (
        alt.Chart(fc_df)
        .mark_line(color="#0D47A1", strokeWidth=2.4, strokeDash=[5, 3])
        .encode(x="Date:T", y="mean:Q")
    )
    inicio_fc = (
        alt.Chart(pd.DataFrame({"Date": [fc_df["Date"].iloc[0]]}))
        .mark_rule(color="#CFD8DC", strokeDash=[4, 4])
        .encode(x="Date:T")
    )

    # Conjunto combinado (histórico + media del pronóstico): permite que el
    # cursor seleccione el punto más cercano en CUALQUIER zona de la gráfica, no
    # solo sobre el histórico. Antes el hover no reaccionaba en el tramo futuro.
    sel_df = pd.concat([
        hist[["Date", "value"]],
        fc_core[["Date", "mean"]].rename(columns={"mean": "value"}),
    ], ignore_index=True).dropna()

    # Capa transparente que cubre toda la línea de tiempo y captura el cursor.
    selectors = (
        alt.Chart(sel_df)
        .mark_point(opacity=0, size=200)
        .encode(x="Date:T", y=alt.Y("value:Q", scale=alt.Scale(zero=False)))
        .add_params(hover)
    )
    # Guía vertical en la fecha del punto más cercano al cursor.
    hover_rule = (
        alt.Chart(sel_df)
        .mark_rule(color="#90A4AE", strokeWidth=1)
        .encode(x="Date:T")
        .transform_filter(hover)
    )
    # Histórico: resalta el punto observado más cercano y muestra su valor.
    pts_hist = (
        alt.Chart(hist)
        .mark_circle(size=85, color="#37474F")
        .encode(
            x="Date:T",
            y=alt.Y("value:Q", scale=alt.Scale(zero=False)),
            opacity=alt.condition(hover, alt.value(1), alt.value(0)),
            tooltip=[
                alt.Tooltip("Date:T", title="Fecha", format="%Y-%m-%d"),
                alt.Tooltip("value:Q", title="Observado", format=".1f"),
            ],
        )
    )
    # Pronóstico: son pocos puntos, así que se dibujan SIEMPRE visibles y con su
    # tooltip. Pasar el cursor sobre cualquiera muestra la media y el IC del 90%.
    pts_fc = (
        alt.Chart(fc_core)
        .mark_circle(size=75, color="#0D47A1")
        .encode(
            x="Date:T",
            y=alt.Y("mean:Q", scale=alt.Scale(zero=False)),
            tooltip=[
                alt.Tooltip("Date:T", title="Fecha", format="%Y-%m-%d"),
                alt.Tooltip("mean:Q", title="Pronóstico", format=".1f"),
                alt.Tooltip("lower:Q", title="Inf. 90%", format=".1f"),
                alt.Tooltip("upper:Q", title="Sup. 90%", format=".1f"),
            ],
        )
    )

    # pts_fc va al final para quedar encima y captar el hover directo.
    layers += [line_hist, line_fc, inicio_fc, selectors, hover_rule, pts_hist, pts_fc]
    return alt.layer(*layers).interactive()


def render_charts():
    """Pestaña de pronósticos interactivos, diarios y mensuales."""
    st.subheader("Pronósticos interactivos")
    st.caption(
        "Selecciona una serie y la granularidad. La línea oscura es el histórico "
        "observado; la línea azul punteada es el pronóstico del modelo y la banda "
        "es el intervalo de confianza del 90%. La gráfica permite zoom y desplazamiento."
    )

    hist_all = load_history()
    if hist_all is None:
        st.warning("No hay datos procesados. Ejecuta el pipeline: `python -m src.pipeline`.")
        return

    c1, c2, c3 = st.columns([2, 1, 1])
    serie = c1.selectbox("Serie", list(SERIES_OPTIONS), key="chart_serie")
    gran = c2.radio("Granularidad", ["Mensual", "Diario"], horizontal=True, key="chart_gran")
    show_paths = c3.checkbox("Trayectorias simuladas", value=True, key="chart_paths",
                             help="Caminos aleatorios coherentes con la banda; muestran "
                                  "futuros plausibles con saltos alrededor del pronóstico.")

    hist_col, fc_key, ylabel = SERIES_OPTIONS[serie]

    if gran == "Diario":
        fc_all = load_daily_forecast()
        hist = (
            hist_all[[hist_col]]
            .rename(columns={hist_col: "value"})
            .reset_index()
            .tail(250)
        )
        nota = "Pronóstico diario a 22 días hábiles (sistema VECM: las tres materias se proyectan en conjunto)."
    else:
        fc_all = load_forecast()
        hist = (
            hist_all[[hist_col]]
            .resample("MS").mean()
            .rename(columns={hist_col: "value"})
            .reset_index()
            .tail(36)
        )
        nota = "Pronóstico mensual a 3 meses (sistema VECM cointegrado: las tres materias se proyectan en conjunto)."

    if fc_all is None or fc_key not in fc_all:
        st.warning(
            "Pronóstico no disponible para esta serie y granularidad. "
            "Ejecuta el pipeline para generarlo."
        )
        return

    st.altair_chart(
        _build_forecast_chart(hist, fc_all[fc_key], ylabel, show_paths=show_paths),
        use_container_width=True,
    )
    st.caption(nota)
    if show_paths:
        st.caption(
            "Las líneas tenues son trayectorias simuladas: el futuro real tendrá "
            "saltos, pero son impredecibles, así que el modelo proyecta el valor "
            "esperado (línea punteada) y cuantifica los saltos con la banda."
        )

    fc = fc_all[fc_key]
    tabla = pd.DataFrame({
        "Fecha": fc["dates"],
        "Pronóstico": [round(v, 1) for v in fc["mean"]],
        "Inf. 90%": [round(v, 1) for v in fc["lower"]],
        "Sup. 90%": [round(v, 1) for v in fc["upper"]],
    })
    with st.expander("Ver tabla del pronóstico"):
        st.dataframe(tabla, hide_index=True, use_container_width=True)


# ── Panel lateral: solo nueva conversación ───────────────────────────────────
with st.sidebar:
    st.markdown("### 🏗️ Agente de costos")
    st.caption(
        "Pregunta sobre la relación entre insumos y equipos, el pronóstico, "
        "escenarios hipotéticos o el contexto de mercado."
    )
    st.divider()
    if st.button("🗑️ Nueva conversación", use_container_width=True):
        st.session_state.messages = []
        get_agent().reset()
        st.rerun()


# ── Área principal ───────────────────────────────────────────────────────────
st.title("Agente de costos de equipos de construcción")
st.caption(
    "Consulta la relación entre materias primas y equipos, el pronóstico con sus "
    "intervalos o el contexto de mercado, y explora las proyecciones en gráficas."
)

tab_chat, tab_graficas = st.tabs(["💬 Agente", "📈 Pronósticos interactivos"])

# ── Pestaña: gráficas interactivas ───────────────────────────────────────────
with tab_graficas:
    render_charts()

# ── Pestaña: chat ────────────────────────────────────────────────────────────
with tab_chat:
    if "messages" not in st.session_state:
        st.session_state.messages = []

    # Sugerencias de preguntas: siempre visibles en un expander.
    # Se despliegan automáticamente al inicio y quedan colapsadas durante la
    # conversación, pero siguen accesibles sin reiniciar.
    with st.expander("💡 Preguntas de ejemplo", expanded=not st.session_state.messages):
        cols = st.columns(2)
        suggestions = [
            "¿Cuáles son los determinantes del costo del Equipo 1 y el Equipo 2, y cómo viene la tendencia respecto a los últimos meses observados?",
            "¿Cuál será el costo del Equipo 2 dentro de 2 meses y cuánta incertidumbre tiene ese estimado?",
            "Si Y sufre un shock negativo del 15% el próximo mes, ¿cómo quedan los costos de ambos equipos y a cuál afecta más?",
            "¿Por qué validaste la relación entre materias primas y equipos con cointegración en lugar de confiar solo en el R²?",
            "¿El pronóstico del Equipo 1 para los próximos tres meses es optimista o pesimista dado el contexto actual del mercado de materias primas?",
            "¿Qué pasaría con el presupuesto del Equipo 2 si X sube un 20% el próximo mes? ¿Por qué X tiene menos impacto en el Equipo 1 que en el Equipo 2?",
        ]
        for i, s in enumerate(suggestions):
            if cols[i % 2].button(s, key=f"sug_{i}", use_container_width=True):
                st.session_state.pending_question = s
                st.rerun()

    # Etiquetas legibles para mostrar qué herramientas usó el agente.
    tool_labels = {
        "consultar_resultados": "📊 Resultados del modelo",
        "buscar_mercado": "🌐 Búsqueda de mercado",
        "simular_escenario": "🔮 Escenario / pronóstico",
        "consultar_metodologia": "📖 Metodología (informe)",
    }

    def _md(text: str) -> None:
        """Renderiza texto escapando $ de moneda para que Streamlit no los interprete como LaTeX."""
        import re
        safe = re.sub(r'\$(?=[\d,.])', r'\\$', text)
        st.markdown(safe)

    def _show_tools(tools: list[str]) -> None:
        if tools:
            etiquetas = " · ".join(tool_labels.get(t, t) for t in tools)
            st.caption(f"🔧 Herramientas usadas: {etiquetas}")

    # El historial vive en un contenedor de altura fija, así el cuadro de texto
    # queda debajo y nunca tapa el último mensaje.
    chat_box = st.container(height=440)
    with chat_box:
        for msg in st.session_state.messages:
            with st.chat_message(msg["role"]):
                if msg["role"] == "assistant":
                    _md(msg["content"])
                    _show_tools(msg.get("tools", []))
                else:
                    st.markdown(msg["content"])

    # Una sugerencia pulsada o el texto escrito disparan la misma lógica.
    # chat_input debe llamarse siempre (no en cortocircuito) para que Streamlit
    # lo renderice incluso cuando hay una pregunta pendiente de un botón.
    pending = st.session_state.pop("pending_question", None)
    typed = st.chat_input("Escribe tu pregunta...")
    question = pending or typed
    if question:
        st.session_state.messages.append({"role": "user", "content": question})
        with chat_box:
            with st.chat_message("user"):
                st.markdown(question)
            with st.chat_message("assistant"):
                with st.spinner("Pensando y consultando herramientas..."):
                    agent = get_agent()
                    answer = agent.ask(question)
                    tools = list(agent.last_used_tools)
                _md(answer)
                _show_tools(tools)
        st.session_state.messages.append(
            {"role": "assistant", "content": answer, "tools": tools}
        )
