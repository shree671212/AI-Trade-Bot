$ErrorActionPreference = "SilentlyContinue"
$ProjectRoot = Split-Path -Parent $PSScriptRoot
$PidFile = Join-Path $ProjectRoot "logs\marketpilot_dashboard.pid"

$Stopped = $false
if (Test-Path $PidFile) {
    $TargetPid = (Get-Content $PidFile | Select-Object -First 1).Trim()
    if ($TargetPid -match "^\d+$") {
        $Proc = Get-Process -Id ([int]$TargetPid) -ErrorAction SilentlyContinue
        if ($Proc) {
            taskkill /PID $TargetPid /T /F | Out-Null
            Write-Host "Stopped MarketPilot AI dashboard process tree (PID $TargetPid)." -ForegroundColor Green
            $Stopped = $true
        }
    }
    Remove-Item $PidFile -Force -ErrorAction SilentlyContinue
}

# Fallback lookup by command line for Streamlit dashboard
$Matches = Get-CimInstance Win32_Process | Where-Object {
    $_.CommandLine -like "*marketpilot*dashboard*app.py*"
}
foreach ($m in $Matches) {
    taskkill /PID $m.ProcessId /T /F | Out-Null
    Write-Host "Stopped leftover MarketPilot AI process (PID $($m.ProcessId))." -ForegroundColor Green
    $Stopped = $true
}

if (-not $Stopped) {
    Write-Host "No running MarketPilot AI dashboard process found." -ForegroundColor Yellow
}
