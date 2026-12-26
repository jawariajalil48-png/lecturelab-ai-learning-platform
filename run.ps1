$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot
Write-Host "LectureLab - starting setup..."
try { py -3.12 --version | Out-Null }
catch {
    Write-Host "ERROR: Python 3.12 was not found. Install Python 3.12, then retry."
    Read-Host "Press Enter to close"
    exit 1
}
if (-not (Test-Path ".venv\Scripts\python.exe")) {
    Write-Host "Creating virtual environment with Python 3.12..."
    py -3.12 -m venv .venv
}
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass -Force
& ".\.venv\Scripts\Activate.ps1"
Write-Host "Installing pinned requirements..."
python -m pip install -r requirements.txt
Write-Host "Starting LectureLab at http://localhost:8501 (Ctrl+C to stop)"
streamlit run app.py
