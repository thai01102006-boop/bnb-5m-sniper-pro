param(
    [int]$Port = 8001
)

$ErrorActionPreference = "Stop"
$ScriptDir = Split-Path -Parent $MyInvocation.MyCommand.Path
$Exe = Join-Path $ScriptDir "cloudflared.exe"
if (-not (Test-Path $Exe)) {
    Write-Host "Downloading cloudflared-windows-amd64.exe..." -ForegroundColor Cyan
    Invoke-WebRequest -Uri "https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-windows-amd64.exe" -OutFile $Exe -UseBasicParsing
}
Write-Host "Starting Cloudflare Quick Tunnel -> http://127.0.0.1:$Port" -ForegroundColor Green
& $Exe tunnel --no-autoupdate --url "http://127.0.0.1:$Port"
