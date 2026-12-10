@echo off
rem Console de developpement (calibration, annotation, evaluation, benchmark, Dataset Studio).
setlocal
cd /d "%~dp0"
set "PYTHON=%~dp0.venv\Scripts\python.exe"
if not exist "%PYTHON%" (echo [ERREUR] Cree .venv et installe requirements.txt avant de lancer. & exit /b 2)
"%PYTHON%" -m streamlit run dashboard.py
