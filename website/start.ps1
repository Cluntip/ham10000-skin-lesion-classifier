# Start the DermaScope website (builds frontend if needed, then serves API + SPA on http://127.0.0.1:8000)
$ErrorActionPreference = "Stop"
$WebsiteDir = Split-Path -Parent $MyInvocation.MyCommand.Path
$FrontendDir = Join-Path $WebsiteDir "frontend"
$BackendFile = Join-Path $WebsiteDir "backend\server.py"

if (-not (Test-Path (Join-Path $FrontendDir "dist\index.html"))) {
    Write-Host "Building frontend..."
    Push-Location $FrontendDir
    npm run build
    Pop-Location
}

Write-Host "Starting DermaScope server at http://127.0.0.1:8000 ..."
python -m uvicorn server:app --app-dir (Join-Path $WebsiteDir "backend") --host 127.0.0.1 --port 8000
