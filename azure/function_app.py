"""Entry point requerido por el runtime de Azure Functions Python v2.

El runtime busca el objeto FunctionApp en function_app.py por convención.
La lógica de inferencia y el handler HTTP están en score.py.
"""
from score import app  # noqa: F401  — re-exporta el FunctionApp al runtime
