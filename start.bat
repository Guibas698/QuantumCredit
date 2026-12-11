@echo off
setlocal EnableExtensions
chcp 65001 >nul
set "PYTHONDONTWRITEBYTECODE=1"

set "PROJECT_ROOT=%~dp0"
if "%PROJECT_ROOT:~-1%"=="\" set "PROJECT_ROOT=%PROJECT_ROOT:~0,-1%"

if defined QC_VENV_DIR (
    set "VENV_DIR=%QC_VENV_DIR%"
) else (
    set "VENV_DIR=%PROJECT_ROOT%\.venv"
)
set "VENV_PY=%VENV_DIR%\Scripts\python.exe"

if /I "%~1"=="--public-only" (
    set "QC_PUBLIC_ONLY=1"
)

if not exist "%VENV_PY%" (
    echo [ERRO] Ambiente virtual dedicado nao encontrado em "%VENV_DIR%".
    echo        Execute setup.bat uma unica vez antes de iniciar o aplicativo.
    exit /b 1
)

"%VENV_PY%" "%PROJECT_ROOT%\app\check_env.py" --quick
if errorlevel 1 (
    echo [ERRO] Verificacao previa do ambiente "%VENV_PY%" falhou.
    echo        Execute setup.bat para alinhar as dependencias.
    exit /b 1
)

if not defined QC_PORT (
    if defined PORT (
        set "QC_PORT=%PORT%"
    ) else (
        set "QC_PORT=8501"
    )
)

echo ============================================================================
echo  QuantumCredit - Credit Risk Lab
echo  Interpretador : "%VENV_PY%"
echo  Endereco local: http://localhost:%QC_PORT%
echo  Pressione Ctrl+C nesta janela para encerrar o servidor.
echo ============================================================================
echo.

"%VENV_PY%" -m streamlit run "%PROJECT_ROOT%\app\main.py" --server.port %QC_PORT%
exit /b %ERRORLEVEL%
