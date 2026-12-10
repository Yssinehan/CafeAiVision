@echo off
setlocal
cd /d "%~dp0"
set "PYTHON=%~dp0.venv\Scripts\python.exe"
if not exist "%PYTHON%" (echo [ERREUR] Cree .venv et installe requirements.txt avant de lancer. & exit /b 2)
if not defined CAFEVISION_MODEL_PATH set "CAFEVISION_MODEL_PATH=%~dp0models\beverage_v1\best.pt"
if not defined CAFEVISION_DATA_DIR set "CAFEVISION_DATA_DIR=%~dp0.cafevision-data"
if not defined CAFEVISION_WARMUP set "CAFEVISION_WARMUP=1"
if not defined CAFEVISION_POS_SYNC set "CAFEVISION_POS_SYNC=1"
echo CafeVision Vision Core : http://localhost:8000/
start "" "http://localhost:8000/"
"%PYTHON%" -m uvicorn cafevision.api:app --host 0.0.0.0 --port 8000
