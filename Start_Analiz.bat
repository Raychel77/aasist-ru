@echo off
setlocal
chcp 65001 >nul
cd /d "%~dp0"
set "RUNNER=%~dp0.venv\Scripts\python.exe"
if not exist "%RUNNER%" (
    echo Не найдено окружение .venv. Выполните команды установки из README.md.
    pause
    exit /b 1
)
echo Запускается анализатор речи. Дождитесь открытия браузера.
echo Для остановки нажмите Ctrl+C или закройте это окно.
"%RUNNER%" -B -X utf8 -m streamlit run app_explain.py --server.address 127.0.0.1 --browser.serverAddress 127.0.0.1 --browser.gatherUsageStats false --server.showEmailPrompt false --server.headless false --server.fileWatcherType none
if errorlevel 1 pause
