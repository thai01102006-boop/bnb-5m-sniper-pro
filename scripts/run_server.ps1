param(
    [int]$Port = 8001,
    [switch]$NoLiveFeeds
)

$ErrorActionPreference = "Stop"

$ScriptDir = Split-Path -Parent $MyInvocation.MyCommand.Path
$ProjectRoot = Split-Path -Parent $ScriptDir
Set-Location $ProjectRoot

$PythonExe = Join-Path $ProjectRoot ".venv\Scripts\python.exe"
if (-not (Test-Path $PythonExe)) {
    Write-Host "[ERROR] Virtual environment not found at $PythonExe" -ForegroundColor Red
    Write-Host "Create it first with: py -3.12 -m venv .venv ; .\.venv\Scripts\python.exe -m pip install -r requirements.txt" -ForegroundColor Yellow
    exit 1
}

if ($NoLiveFeeds) {
    $env:SNIPER_ENABLE_LIVE_FEEDS = "0"
} else {
    $env:SNIPER_ENABLE_LIVE_FEEDS = "1"
}
$env:SNIPER_PORT = "$Port"

$LanIps = @()
try {
    $LanIps = Get-NetIPAddress -AddressFamily IPv4 -ErrorAction Stop |
        Where-Object {
            $_.IPAddress -notlike "127.*" -and
            $_.IPAddress -notlike "169.254.*" -and
            $_.AddressState -eq "Preferred"
        } |
        Select-Object -ExpandProperty IPAddress -Unique
} catch {
    try {
        $HostEntry = [System.Net.Dns]::GetHostEntry([System.Net.Dns]::GetHostName())
        $LanIps = $HostEntry.AddressList |
            Where-Object { $_.AddressFamily -eq [System.Net.Sockets.AddressFamily]::InterNetwork } |
            ForEach-Object { $_.IPAddressToString } |
            Where-Object { $_ -notlike "127.*" -and $_ -notlike "169.254.*" } |
            Select-Object -Unique
    } catch {
        $LanIps = @()
    }
}

Write-Host "================================================================" -ForegroundColor Cyan
Write-Host "  BNB 5m Sniper Pro - Realtime Web Server (Windows 11 / PowerShell 7)" -ForegroundColor Cyan
Write-Host "================================================================" -ForegroundColor Cyan
Write-Host ("  PC Local URL   : http://localhost:{0}" -f $Port) -ForegroundColor Green
if ($LanIps.Count -gt 0) {
    foreach ($ip in $LanIps) {
        Write-Host ("  Phone Wi-Fi URL: http://{0}:{1}" -f $ip, $Port) -ForegroundColor Yellow
    }
} else {
    Write-Host ("  Phone Wi-Fi URL: http://<LAN_IP>:{0} (check ipconfig)" -f $Port) -ForegroundColor Yellow
}
Write-Host "  Press Ctrl+C to stop the server." -ForegroundColor DarkGray
Write-Host "================================================================" -ForegroundColor Cyan

& $PythonExe -m uvicorn app.main:app --host 0.0.0.0 --port $Port
