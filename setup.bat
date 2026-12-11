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
    set "VENV_DIR=%PROJECT_ROOT%\.venv"
)
set "VENV_PY=%VENV_DIR%\Scripts\python.exe"

set "INSTALL_MODE=full"
set "REQ_FILE=%PROJECT_ROOT%\app\requirements.txt"
set "CHECK_ARGS="
if /I "%~1"=="--public-only" (
    set "INSTALL_MODE=public"
    set "REQ_FILE=%PROJECT_ROOT%\requirements-app.txt"
    set "CHECK_ARGS=--public-only"
)

if not exist "%PROJECT_ROOT%\artifacts\private" (
    mkdir "%PROJECT_ROOT%\artifacts\private"
)

if exist "%VENV_PY%" (
    echo [1/4] Ambiente virtual dedicado localizado em "%VENV_DIR%".
    goto :venv_ready
)

set "BASE_PY="
if defined QC_PYTHON (
    if exist "%QC_PYTHON%" set "BASE_PY=%QC_PYTHON%"
)
if not defined BASE_PY (
    where py >nul 2>nul && (
        for /f "delims=" %%P in ('py -3 -c "import sys; assert sys.version_info >= (3, 11); print(sys.executable)" 2^>nul') do set "BASE_PY=%%P"
    )
)
if not defined BASE_PY (
    where python >nul 2>nul && (
        for /f "delims=" %%P in ('python -c "import sys; assert sys.version_info >= (3, 11); print(sys.executable)" 2^>nul') do set "BASE_PY=%%P"
    )
)
if not defined BASE_PY (
    echo [ERRO] Python 3.11+ nao foi localizado no Windows.
    echo        Instale Python 3.11 ou 3.12 ^(64-bit^) ou defina QC_PYTHON com o caminho do python.exe.
    exit /b 1
)

echo [1/4] Interpretador base descoberto : "%BASE_PY%"
echo       Criando ambiente virtual isolado em "%VENV_DIR%"...
"%BASE_PY%" -m venv "%VENV_DIR%"
if errorlevel 1 (
    echo [ERRO] Falha ao criar o ambiente virtual dedicado. Verifique permissoes e espaco em disco.
    exit /b 1
)

:venv_ready
echo [2/4] Interpretador dedicado ^(instalacao e execucao^): "%VENV_PY%"
"%VENV_PY%" -m pip --version >nul 2>nul
if errorlevel 1 (
    echo       Inicializando pip no ambiente virtual dedicado...
    "%VENV_PY%" -m ensurepip --upgrade
    if errorlevel 1 (
        echo [ERRO] Nao foi possivel habilitar pip em "%VENV_PY%".
        exit /b 1
    )
)

echo [3/4] Instalando dependencias ^(%INSTALL_MODE%: "%REQ_FILE%"^)...
"%VENV_PY%" -m pip install --no-cache-dir --retries 5 --timeout 60 --disable-pip-version-check -r "%REQ_FILE%"
if errorlevel 1 (
    echo.
    echo [ERRO] Falha ao instalar dependencias no ambiente virtual "%VENV_DIR%".
    exit /b 1
)

echo [4/4] Validando runtime, assinatura cientifica e pacotes da Etapa 08...
"%VENV_PY%" "%PROJECT_ROOT%\app\check_env.py" %CHECK_ARGS%
if errorlevel 1 (
    echo.
    echo [ERRO] Validacao do ambiente falhou. Revise o diagnostico acima.
    exit /b 1
)

echo.
echo ============================================================================
echo  Preparacao concluida com sucesso! Execute start.bat para abrir o sistema.
echo ============================================================================
exit /b 0
