@echo off
setlocal EnableExtensions
chcp 65001 >nul
set "PYTHONDONTWRITEBYTECODE=1"

set "PROJECT_ROOT=%~dp0"
if "%PROJECT_ROOT:~-1%"=="\" set "PROJECT_ROOT=%PROJECT_ROOT:~0,-1%"

set "VENV_PY="
if defined QC_VENV_DIR (
    if exist "%QC_VENV_DIR%\Scripts\python.exe" set "VENV_PY=%QC_VENV_DIR%\Scripts\python.exe"
)
if not defined VENV_PY (
    if exist "%USERPROFILE%\.quantumcredit_venv\Scripts\python.exe" set "VENV_PY=%USERPROFILE%\.quantumcredit_venv\Scripts\python.exe"
)
if not defined VENV_PY (
    if exist "%PROJECT_ROOT%\.venv\Scripts\python.exe" set "VENV_PY=%PROJECT_ROOT%\.venv\Scripts\python.exe"
)

if not defined VENV_PY (
    echo [ERRO] Ambiente virtual do QuantumCredit nao encontrado.
    echo        Execute setup.bat uma unica vez antes de iniciar o aplicativo.
    exit /b 1
)

"%VENV_PY%" -c "import streamlit, plotly, pandas, numpy" >nul 2>nul
if errorlevel 1 (
    echo [ERRO] Dependencias obrigatorias ausentes no ambiente "%VENV_PY%".
    echo        Execute setup.bat para corrigir o ambiente.
    exit /b 1
)

set "QC_PORT=8501"
if defined PORT set "QC_PORT=%PORT%"

echo ============================================================================
echo  QuantumCredit - Credit Risk Lab
echo  Interpretador : "%VENV_PY%"
echo  Endereco local: http://localhost:%QC_PORT%
echo  Pressione Ctrl+C nesta janela para encerrar o servidor.
echo ============================================================================
echo.

"%VENV_PY%" -m streamlit run "%PROJECT_ROOT%\app\main.py" --server.port %QC_PORT%
exit /b %ERRORLEVEL%
