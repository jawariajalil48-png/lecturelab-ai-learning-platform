@echo off
setlocal
cd /d "%~dp0"
echo LectureLab - starting setup...
where py >nul 2>nul
if errorlevel 1 (
  echo ERROR: Python launcher "py" was not found.
  echo Install Python 3.12 from python.org, then run this file again.
  pause
  exit /b 1
)
py -3.12 --version >nul 2>nul
if errorlevel 1 (
  echo ERROR: Python 3.12 was not found.
  echo Install Python 3.12, then run this file again.
  pause
  exit /b 1
)
if not exist ".venv\Scripts\python.exe" (
  echo Creating virtual environment with Python 3.12...
  py -3.12 -m venv .venv
  if errorlevel 1 (
    echo ERROR: Could not create .venv.
    pause
    exit /b 1
  )
)
call ".venv\Scripts\activate.bat"
echo Installing pinned requirements...
python -m pip install -r requirements.txt
if errorlevel 1 (
  echo ERROR: Package installation failed. Check your internet connection.
  pause
  exit /b 1
)
echo Starting LectureLab at http://localhost:8501
echo Press Ctrl+C in this window to stop it.
streamlit run app.py
if errorlevel 1 (
  echo ERROR: LectureLab stopped with an error. Read the message above.
  pause
  exit /b 1
)
endlocal
