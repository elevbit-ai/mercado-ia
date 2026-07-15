@echo off
cd /d "%~dp0"
python -m venv venv
call venv\Scripts\activate
pip install -r requirements.txt
echo.
echo Instalacao concluida.
echo Comandos:
echo   python mercado.py analisar EURUSD
echo   python mercado.py bootstrap BTCUSDT
echo   python mercado.py treinar
echo   python mercado.py todos
pause