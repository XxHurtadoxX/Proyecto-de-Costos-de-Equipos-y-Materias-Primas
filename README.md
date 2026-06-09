# Estimacion y proyeccion de costos de equipos de construccion

Solucion al caso de estimar el costo de dos equipos criticos a partir de los
precios de mercado de tres materias primas, y de proyectar ese costo hacia los
meses siguientes con su incertidumbre. El proyecto identifica que insumos
explican cada equipo, separa la senal del ruido y entrega un pronostico con
intervalos, expuesto ademas a traves de un agente conversacional.

## Arquitectura

El codigo sigue una arquitectura por capas para mantener separada la logica de
negocio de la infraestructura.

- `src/data` ingesta, limpieza y validacion de calidad de los datos.
- `src/features` ingenieria de variables y rezagos coherentes con el horizonte.
- `src/models` estimacion de la relacion, modelos de pronostico, fabrica de
  modelos e intervalos de confianza.
- `src/evaluation` backtesting temporal y metricas.
- `src/agent` agente de IA, sus herramientas y sus prompts.
- `app` interfaz del agente, con una pestaña de chat y otra de pronósticos
  interactivos diarios y mensuales para las cinco series.
- `azure` documentacion y artefactos del despliegue en la nube.
- `notebooks` cuadernos exploratorios. El primero reconstruye el descubrimiento
  de la relacion estructural y el segundo compara y selecciona el modelo de
  pronostico (ARIMA, Holt-Winters, VAR, VECM, LightGBM y XGBoost) con metricas
  de pronostico probabilistico. La subcarpeta `notebooks/experiments` contiene
  los scripts reproducibles de la busqueda exhaustiva de modelos, incluida la
  prueba de cointegracion de Johansen y la validacion fuera de muestra.

El cambio entre un modelo clasico y uno de machine learning se hace en
`config/config.yaml`, gracias al patron Strategy y a la fabrica de modelos.

## Como ejecutar

```bash
python -m venv .venv
source .venv/bin/activate        # en Windows .venv\Scripts\activate
pip install -r requirements.txt
python -m src.pipeline           # corre el pipeline completo (etapas 1 a 3)
python -m pytest -q              # opcional, ejecuta las pruebas
streamlit run app/streamlit_app.py
```

El repositorio ya incluye los datos de entrada en `data/raw`, las series
procesadas en `data/processed` y los artefactos del modelo en `models`, de modo
que la app y el agente funcionan sin necesidad de reejecutar el pipeline. Para
reejecutar los cuadernos instala ademas `pip install -r requirements-notebooks.txt`
y abre la carpeta `notebooks`.

## Como activar el agente conversacional

El agente vive en la pestaña de chat de la app de Streamlit y decide por si mismo
que herramienta usar (consultar resultados, simular escenarios, buscar contexto
de mercado o consultar la metodologia del informe).

1. Copia la plantilla de variables de entorno y completa las claves:

   ```bash
   cp .env.example .env        # en Windows:  copy .env.example .env
   ```

   - `GROQ_API` (obligatoria): clave gratuita del LLM principal, en
     <https://console.groq.com/keys>.
   - `GOOGLE_API` (recomendada): habilita la busqueda de mercado; clave gratuita
     en <https://aistudio.google.com/app/apikey>.
   - `PREDICT_ENDPOINT` (opcional): URL del endpoint de Azure Functions para los
     escenarios. Si se deja vacia, el agente simula los escenarios localmente.

2. Lanza la app y abre la pestaña **Agente**:

   ```bash
   streamlit run app/streamlit_app.py
   ```

   La pestaña incluye preguntas de ejemplo que ejercitan cada herramienta. El
   proveedor y el modelo del agente se configuran en `config/config.yaml`
   (`agent.llm_provider`, `agent.model_name`).

## Decisiones de diseno

Las decisiones metodologicas, los supuestos y los resultados estan en
`reports/informe.md`.
