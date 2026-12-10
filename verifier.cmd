@echo off
rem Verification complete : tests Python, compilation, puis app mobile (TypeScript + lint).
setlocal
cd /d "%~dp0"
set "PYTHON=%~dp0.venv\Scripts\python.exe"
if not exist "%PYTHON%" (echo [ERREUR] Cree .venv et installe requirements-dev.txt avant de lancer. & exit /b 2)

echo === Tests Python (API, web, caisse, vision, Dataset Studio) ===
"%PYTHON%" -m pytest -q -p no:cacheprovider
if errorlevel 1 exit /b 1

echo === Compilation ===
"%PYTHON%" -m compileall -q cafevision cafevision_dataset_studio dashboard.py dataset_studio_app.py scripts tests
if errorlevel 1 exit /b 1

if exist "mobile\node_modules" (
  echo === App mobile : TypeScript et lint ===
  pushd mobile
  call npx tsc --noEmit
  if errorlevel 1 (popd & exit /b 1)
  call npx expo lint
  if errorlevel 1 (popd & exit /b 1)
  popd
) else (
  echo [INFO] mobile\node_modules absent : lance "npm install" dans mobile\ pour verifier l'app.
)

echo [OK] Toutes les verifications sont passees.
