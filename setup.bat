@echo off
setlocal EnableExtensions
chcp 65001 >nul
set "PYTHONDONTWRITEBYTECODE=1"

echo ============================================================================
echo  QuantumCredit - Credit Risk Lab ^| Preparacao Inicial do Ambiente (Windows)
echo ============================================================================
echo.

set "PROJECT_ROOT=%~dp0"
if "%PROJECT_ROOT:~-1%"=="\" set "PROJECT_ROOT=%PROJECT_ROOT:~0,-1%"

if defined QC_VENV_DIR (
    set "VENV_DIR=%QC_VENV_DIR%"
) else (
    if exist "%PROJECT_ROOT%\.venv\Scripts\python.exe" (
        set "VENV_DIR=%PROJECT_ROOT%\.venv"
    ) else (
        set "VENV_DIR=%USERPROFILE%\.quantumcredit_venv"
    )
)

set "BASE_PY="
if exist "C:\Python313\python.exe" set "BASE_PY=C:\Python313\python.exe"
if not defined BASE_PY (
    where py >nul 2>nul && (
        for /f "delims=" %%P in ('py -3 -c "import sys; print(sys.executable)" 2^>nul') do set "BASE_PY=%%P"
    )
)
if not defined BASE_PY (
    where python >nul 2>nul && (
        for /f "delims=" %%P in ('python -c "import sys; print(sys.executable)" 2^>nul') do set "BASE_PY=%%P"
    )
)

if not defined BASE_PY (
    echo [ERRO] Python 3 nao foi localizado no Windows. Instale Python 3.11+ e tente novamente.
    exit /b 1
)

echo [1/3] Interpretador Python base : "%BASE_PY%"
echo       Ambiente virtual dedicado : "%VENV_DIR%"

if not exist "%PROJECT_ROOT%\artifacts\private" (
    mkdir "%PROJECT_ROOT%\artifacts\private"
)

if not exist "%VENV_DIR%\Scripts\python.exe" (
    echo [2/3] Criando ambiente virtual dedicado em "%VENV_DIR%"...
    "%BASE_PY%" -m venv --without-pip --system-site-packages "%VENV_DIR%"
    if errorlevel 1 (
        echo [ERRO] Falha ao criar o ambiente virtual. Verifique o espaco livre em disco.
        exit /b 1
    )
) else (
    echo [2/3] Ambiente virtual dedicado localizado.
)

set "VENV_PY=%VENV_DIR%\Scripts\python.exe"
set "VENV_SITE=%VENV_DIR%\Lib\site-packages"

echo [3/3] Verificando dependencias, assinatura cientifica e artefatos locais...
"%VENV_PY%" "%PROJECT_ROOT%\app\check_env.py" --align --base-python "%BASE_PY%" --target "%VENV_SITE%"
if errorlevel 1 (
    echo.
    echo [ERRO] Preparacao interrompida. Revise a mensagem acima.
    exit /b 1
)

echo.
echo ============================================================================
echo  Preparacao concluida com sucesso! Execute start.bat para abrir o sistema.
echo ============================================================================
exit /b 0
