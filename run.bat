@echo off
cd /d %~dp0
if not exist .venv (
    py -m venv .venv
    if errorlevel 1 python -m venv .venv
)
call .venv\Scripts\activate
python -c "import ultralytics, cv2, fastapi, uvicorn, numpy; assert tuple(map(int, ultralytics.__version__.split('.')[:2])) >= (8, 4)" >nul 2>&1
if errorlevel 1 (
    echo Installation des dependances...
    python -m pip install --upgrade pip
    pip install -r requirements.txt
)
echo Lancement de AI Restaurant sur http://127.0.0.1:8000
python -m uvicorn app.main:app --host 127.0.0.1 --port 8000
pause
