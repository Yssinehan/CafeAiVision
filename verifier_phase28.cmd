@echo off
setlocal
cd /d "%~dp0"
set "PYTHON=%~dp0.venv\Scripts\python.exe"
if not exist "%PYTHON%" (echo [ERREUR] Cree .venv et installe requirements-dev.txt avant de lancer. & exit /b 2)
echo === Architecture et suite principale ===
"%PYTHON%" -m unittest discover -s tests -v
if errorlevel 1 exit /b 1
echo === Dataset Studio et regressions ===
"%PYTHON%" -m pytest -q -p no:cacheprovider tests\test_studio.py tests\test_phase27_regressions.py
if errorlevel 1 exit /b 1
echo === Dashboard AppTest ===
"%PYTHON%" -m pytest -q -p no:cacheprovider tests\test_dataset_studio_integration.py
if errorlevel 1 exit /b 1
echo === Compilation ===
"%PYTHON%" -m compileall -q cafevision cafevision_dataset_studio dashboard.py dataset_studio_app.py tests
if errorlevel 1 exit /b 1
echo === pip check (conflit Torch/setuptools connu si present) ===
"%PYTHON%" -m pip check
if errorlevel 1 echo [AVERTISSEMENT] Dependances a examiner independamment.
echo [OK] Tests de non-regression passes.
