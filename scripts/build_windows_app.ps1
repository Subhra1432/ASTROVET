[CmdletBinding()]
param([string]$DistPath = 'dist')

$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent $PSScriptRoot
Push-Location -LiteralPath $env:TEMP
try {
    py -3.11 -m pip install -e "${root}[desktop,catboost]" 'pyinstaller>=6.0'
    if ($LASTEXITCODE -ne 0) { throw 'Could not install Windows build dependencies.' }
} finally {
    Pop-Location
}
Set-Location -LiteralPath $root

$assets = @(
    '--add-data', 'artifacts/models:astrovet_assets/artifacts/models',
    '--add-data', 'data/catalogs:astrovet_assets/data/catalogs',
    '--add-data', 'artifacts/reports/research_figures:astrovet_assets/artifacts/reports/research_figures',
    '--add-data', 'docs/ssl_ablation_comparison.json:astrovet_assets/docs'
)
# Ship only inference artifacts, never training tables, paths or saved runs.
foreach ($folder in @('archive_screen_v5','raw_feedback_v7/round_2')) {
    $base = "artifacts/reports/$folder"
    $policy = Get-Content "$base/policy.json" -Raw | ConvertFrom-Json
    $extra = if ($folder -eq 'archive_screen_v5') { 'events.sqlite' } else { 'encoder.npz' }
    foreach ($name in @('policy.json', $extra) + $policy.models) {
        $assets += @('--add-data', "$base/${name}:astrovet_assets/$base")
    }
}
# Package aggregate statistics only. Keep event-by-event evaluation CSVs local.
if (Test-Path 'artifacts/reports/raw_feedback_v7/comparison.csv') {
    New-Item -ItemType Directory -Path 'build/verification' -Force | Out-Null
    py -3.11 -c "import sys,json,pathlib;sys.path.insert(0,'src');from astrovet.ui.archive_metrics import archive_metrics;p=pathlib.Path;summary=archive_metrics(p('artifacts/reports'));assert summary;p('build/verification/archive_summary.json').write_text(json.dumps(summary,allow_nan=False))"
    if ($LASTEXITCODE -ne 0) { throw 'Cannot verify V5 and V7 evaluation records.' }
    $assets += @('--add-data', 'build/verification/archive_summary.json:astrovet_assets/artifacts/reports')
}
# Only ship the published benchmarks. The report directory also contains
# private uploads, run histories and candidate-specific output.
foreach ($name in @('frozen_model_host_bootstrap_v3.json', 'frozen_model_test_evaluation.json',
                    'training_evaluation_report.json', 'injection_recovery_paired_v2.json')) {
    $assets += @('--add-data', "artifacts/reports/${name}:astrovet_assets/artifacts/reports")
}
$sample = 'build/verification/held_out_test.npz'
py -3.11 scripts/prepare_desktop_evaluation.py --output $sample
if ($LASTEXITCODE -ne 0) { throw 'Could not prepare the held-out verification data.' }
if (Test-Path -LiteralPath $sample) {
    $assets += @('--add-data', "${sample}:astrovet_assets/verification")
}
# TLS loads its search backend dynamically, reads fap.csv at runtime, and
# ASTROVET records the installed distribution version in each result.
$tls = @(
    '--collect-submodules', 'transitleastsquares',
    '--collect-data', 'transitleastsquares',
    '--copy-metadata', 'transitleastsquares'
)
py -3.11 -m PyInstaller --collect-binaries catboost --noconfirm --clean --onedir --windowed --name ASTROVET --distpath $DistPath --icon assets/astrovet.ico --paths src --collect-data astrovet.ui --collect-submodules astroquery.mast --hidden-import astroquery.mast --hidden-import astroquery.mast.cutouts @tls @assets desktop_launcher.py
if ($LASTEXITCODE -ne 0) { throw 'Windows app build failed.' }

$exe = (Resolve-Path -LiteralPath (Join-Path $DistPath 'ASTROVET/ASTROVET.exe')).Path
py -3.11 scripts/prepare_release_folder.py $exe
if ($LASTEXITCODE -ne 0) { throw "Could not prepare release folder." }
$check = Start-Process -FilePath $exe -ArgumentList '--smoke-test' -WindowStyle Hidden -PassThru -Wait
if ($check.ExitCode -ne 0) {
    $log = Join-Path (Split-Path -Parent $exe) 'smoke-error.log'
    if (Test-Path -LiteralPath $log) { Get-Content -LiteralPath $log }
    throw "Windows app smoke test failed (exit $($check.ExitCode))."
}
Write-Host "Windows app ready: $exe"
