@echo off
cd /d "%~dp0"
echo Iniciando agente de costos de equipos...
.venv\Scripts\streamlit.exe run app\streamlit_app.py
pause
