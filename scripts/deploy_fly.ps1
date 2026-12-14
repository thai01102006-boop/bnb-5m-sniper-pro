param(
    [string]$AppName = "",
    [string]$Region = "sin",
    [string]$AccessKey = ""
)

$ErrorActionPreference = "Stop"
[Console]::OutputEncoding = [System.Text.Encoding]::UTF8

$ScriptDir = Split-Path -Parent $MyInvocation.MyCommand.Path
$ProjectRoot = Split-Path -Parent $ScriptDir
Set-Location $ProjectRoot

if (-not $AppName -and (Test-Path "fly.toml")) {
    $m = Select-String -Path "fly.toml" -Pattern '^\s*app\s*=\s*"([^"]+)"'
    if ($m) { $AppName = $m.Matches[0].Groups[1].Value }
}
if (-not $AppName) {
    throw "Missing -AppName and no app name found in fly.toml"
}

$FlyBinDir = Join-Path $env:USERPROFILE ".fly\bin"
if (Test-Path $FlyBinDir) {
    if ($env:Path -notlike "*$FlyBinDir*") {
        $env:Path = "$FlyBinDir;$env:Path"
    }
}
$FlyExe = Join-Path $FlyBinDir "flyctl.exe"
if (-not (Test-Path $FlyExe)) {
    $cmd = Get-Command flyctl -ErrorAction SilentlyContinue
    if ($cmd) {
        $FlyExe = $cmd.Source
    } else {
        Write-Host "[deploy_fly] Installing flyctl..." -ForegroundColor Cyan
        iwr https://fly.io/install.ps1 -useb | iex
        if (-not (Test-Path $FlyExe)) { throw "flyctl installation failed" }
    }
}

if (-not $AccessKey) {
    $chars = "abcdefghijkmnopqrstuvwxyzABCDEFGHJKLMNPQRSTUVWXYZ23456789"
    $rng = New-Object System.Random
    $AccessKey = -join (1..16 | ForEach-Object { $chars[$rng.Next(0, $chars.Length)] })
    Write-Host "[deploy_fly] Generated SNIPER_ACCESS_KEY=$AccessKey" -ForegroundColor Yellow
}

$PublicUrl = "https://$AppName.fly.dev"

Write-Host "[deploy_fly] Ensuring Fly app '$AppName' exists..." -ForegroundColor Cyan
$prevErr = $ErrorActionPreference
$ErrorActionPreference = "Continue"
$createOut = & $FlyExe apps create $AppName 2>&1
$createExit = $LASTEXITCODE
$ErrorActionPreference = $prevErr
if ($createExit -ne 0 -and ($createOut -join "`n") -notmatch "already exists|already been taken") {
    Write-Host ($createOut -join "`n")
    throw "Failed to create Fly app $AppName"
}

$volJson = & $FlyExe volumes list -a $AppName --json | ConvertFrom-Json
$hasVol = $false
if ($volJson) {
    foreach ($v in $volJson) {
        if ($v.Name -eq "sniper_data" -or $v.name -eq "sniper_data") {
            $hasVol = $true
            break
        }
    }
}
if (-not $hasVol) {
    Write-Host "[deploy_fly] Creating 1GB volume 'sniper_data' in '$Region'..." -ForegroundColor Cyan
    & $FlyExe volumes create sniper_data --region $Region --size 1 -a $AppName -y
    if ($LASTEXITCODE -ne 0) { throw "Volume creation failed" }
}

Write-Host "[deploy_fly] Setting secrets SNIPER_ACCESS_KEY and SNIPER_PUBLIC_URL=$PublicUrl..." -ForegroundColor Cyan
& $FlyExe secrets set "SNIPER_ACCESS_KEY=$AccessKey" "SNIPER_PUBLIC_URL=$PublicUrl" -a $AppName --stage
if ($LASTEXITCODE -ne 0) { throw "Setting secrets failed" }

Write-Host "[deploy_fly] Deploying to Fly.io (remote builder)..." -ForegroundColor Cyan
& $FlyExe deploy --remote-only --ha=false -a $AppName
if ($LASTEXITCODE -ne 0) { throw "Fly deploy failed" }

Write-Host "================================================================" -ForegroundColor Green
Write-Host ("  Cloud URL  : {0}/?key={1}" -f $PublicUrl, $AccessKey) -ForegroundColor Green
Write-Host ("  Access Key : {0}" -f $AccessKey) -ForegroundColor Yellow
Write-Host "================================================================" -ForegroundColor Green
