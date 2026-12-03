$ErrorActionPreference = "Stop"
$ProjectRoot = Split-Path -Parent $PSScriptRoot
Set-Location $ProjectRoot

$PythonExe = Join-Path $ProjectRoot ".venv\Scripts\python.exe"
if (-not (Test-Path $PythonExe)) {
    Write-Host "Creating Python virtual environment in .venv..." -ForegroundColor Yellow
    python -m venv (Join-Path $ProjectRoot ".venv")
    & $PythonExe -m pip install -r (Join-Path $ProjectRoot "requirements.txt")
}

$LogsDir = Join-Path $ProjectRoot "logs"
if (-not (Test-Path $LogsDir)) {
    New-Item -ItemType Directory -Path $LogsDir | Out-Null
}

$SamplesDir = Join-Path $ProjectRoot "data\samples"
if (-not (Test-Path $SamplesDir) -or ((Get-ChildItem $SamplesDir -Filter "*.csv" -ErrorAction SilentlyContinue).Count -eq 0)) {
    Write-Host "Generating sample CSV datasets for offline demo..." -ForegroundColor Cyan
    & $PythonExe -m marketpilot.app export-samples
}

$PidFile = Join-Path $LogsDir "marketpilot_dashboard.pid"
if (Test-Path $PidFile) {
    $ExistingPid = Get-Content $PidFile -ErrorAction SilentlyContinue
    if ($ExistingPid -and (Get-Process -Id $ExistingPid -ErrorAction SilentlyContinue)) {
        Write-Host "MarketPilot AI dashboard is already running (PID $ExistingPid)." -ForegroundColor Green
        Write-Host "Open in browser: http://localhost:8501" -ForegroundColor Cyan
        exit 0
    }
    Remove-Item $PidFile -Force -ErrorAction SilentlyContinue
}

Write-Host "Starting MarketPilot AI Dashboard (PAPER TRADING MODE ONLY)..." -ForegroundColor Green
$Proc = Start-Process -FilePath $PythonExe `
    -ArgumentList "-m", "streamlit", "run", "marketpilot/dashboard/app.py", "--server.port", "8501", "--server.address", "127.0.0.1", "--browser.gatherUsageStats", "false" `
    -WorkingDirectory $ProjectRoot `
    -PassThru

$Proc.Id | Set-Content -Path $PidFile -Encoding ascii
Write-Host "MarketPilot AI started (PID $($Proc.Id))." -ForegroundColor Green
Write-Host "Dashboard URL: http://localhost:8501" -ForegroundColor Cyan
Write-Host "Run .\stop_marketpilot.bat or .\scripts\stop_marketpilot.ps1 to stop." -ForegroundColor Yellow
