
@echo off
title SmartPark-AI V3
cd /d "%~dp0"

echo ==========================================
echo       SmartPark-AI Version 3.0
echo       Parking Management System
echo ==========================================
echo.

if not exist ".venv\Scripts\python.exe" (
    echo Python virtual environment not found.
    pause
    exit /b 1
)

if not exist "models\smartpark_yolo_v3.pt" (
    echo YOLO V3 model not found.
    pause
    exit /b 1
)

if not exist "models\smartpark_cnn_v3.keras" (
    echo CNN V3 model not found.
    pause
    exit /b 1
)

echo Starting SmartPark...
echo.

".venv\Scripts\python.exe" -m streamlit run app/dashboard.py --server.port 8502

pause
