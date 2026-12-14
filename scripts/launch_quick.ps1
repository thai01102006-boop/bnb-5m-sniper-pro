param(
    [int]$Port = 8001,
    [switch]$NoBrowser
)

$ErrorActionPreference = "Stop"
[Console]::OutputEncoding = [System.Text.Encoding]::UTF8
try {
    $Host.UI.RawUI.WindowTitle = "BNB 5m Sniper Pro"
} catch {}

$ScriptDir = Split-Path -Parent $MyInvocation.MyCommand.Path
$ProjectRoot = Split-Path -Parent $ScriptDir
Set-Location $ProjectRoot

$LocalUrl = "http://localhost:$Port"
$HealthUrl = "http://127.0.0.1:$Port/api/health"

$Health = $null
try {
    $Health = Invoke-RestMethod -Uri $HealthUrl -TimeoutSec 2
} catch {
    $Health = $null
}

if ($null -ne $Health -and $Health.status -eq "ok") {
    Write-Host "================================================================" -ForegroundColor Cyan
    Write-Host "  BNB 5m Sniper Pro dang chay san!" -ForegroundColor Green
    Write-Host ("  Web PC         : {0}" -f $LocalUrl) -ForegroundColor Green
    if ($Health.primary_lan_url) {
        Write-Host ("  Phone Wi-Fi URL: {0}" -f $Health.primary_lan_url) -ForegroundColor Yellow
    }
    Write-Host "================================================================" -ForegroundColor Cyan
    if (-not $NoBrowser) {
        Start-Process $LocalUrl
        Start-Sleep -Seconds 2
    }
    exit 0
}

if (-not $NoBrowser) {
    $WaitAndOpenScript = @"
`$ErrorActionPreference = 'SilentlyContinue'
for (`$i = 0; `$i -lt 40; `$i++) {
    try {
        `$r = Invoke-RestMethod -Uri '$HealthUrl' -TimeoutSec 1
        if (`$r -and `$r.status -eq 'ok') {
            Start-Process '$LocalUrl'
            break
        }
    } catch {}
    Start-Sleep -Milliseconds 500
}
"@
    $EncodedCmd = [Convert]::ToBase64String([System.Text.Encoding]::Unicode.GetBytes($WaitAndOpenScript))
    Start-Process -FilePath "powershell.exe" -ArgumentList @("-NoProfile", "-WindowStyle", "Hidden", "-EncodedCommand", $EncodedCmd) | Out-Null
}

try {
    & (Join-Path $ScriptDir "run_server.ps1") -Port $Port
    if ($LASTEXITCODE -and $LASTEXITCODE -ne 0) {
        throw "run_server.ps1 exited with code $LASTEXITCODE"
    }
} catch {
    Write-Host "[ERROR] Khong the khoi dong BNB 5m Sniper Pro: $_" -ForegroundColor Red
    if (-not $NoBrowser) {
        Read-Host "Nhan Enter de dong..."
    }
    exit 1
}
