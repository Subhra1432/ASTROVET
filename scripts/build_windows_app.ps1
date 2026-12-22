[CmdletBinding()]
param()

$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent $PSScriptRoot
Push-Location -LiteralPath $env:TEMP
try {
    python -m pip install -e "${root}[desktop]" 'pyinstaller>=6.0'
    if ($LASTEXITCODE -ne 0) { throw 'Could not install Windows build dependencies.' }
} finally {
    Pop-Location
}
Set-Location -LiteralPath $root

$assets = @(
    '--add-data', 'artifacts/models:astrovet_assets/artifacts/models',
    '--add-data', 'data/catalogs:astrovet_assets/data/catalogs',
    '--add-data', 'artifacts/reports/research_figures:astrovet_assets/artifacts/reports/research_figures'
)
python -m PyInstaller --noconfirm --clean --onedir --windowed --name ASTROVET --icon assets/astrovet.ico --paths src --collect-data astrovet.ui @assets desktop_launcher.py
if ($LASTEXITCODE -ne 0) { throw 'Windows app build failed.' }

& (Join-Path $root 'dist/ASTROVET/ASTROVET.exe') --smoke-test
if ($LASTEXITCODE -ne 0) { throw 'Windows app smoke test failed.' }
Copy-Item -LiteralPath (Join-Path $root 'dist/ASTROVET/ASTROVET.exe') -Destination (Join-Path $root 'dist/ASTROVET/ASTROVET-Desktop.exe') -Force
Write-Host 'Windows app ready: dist/ASTROVET/ASTROVET-Desktop.exe'
