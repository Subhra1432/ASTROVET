[CmdletBinding()]
param([int]$Port = 8080, [string]$ModelArtifact)
$ErrorActionPreference = 'Stop'
$ProjectRoot = Split-Path -Parent $PSScriptRoot
$DataRoot = 'D:\Final Year Project\ASTROVET_data\artifacts\models\planet_disposition_prototype'
$SslCheckpoint = Join-Path $DataRoot 'ssl_encoder_trainhosts_v1.npz'
$FusionModel = Join-Path $DataRoot 'ssl_physics_fusion\astrovet_ssl_physics_fusion_research.joblib'
if ($ModelArtifact) { $FusionModel = (Resolve-Path -LiteralPath $ModelArtifact).Path }
foreach ($RequiredPath in @($SslCheckpoint, $FusionModel)) {
    if (-not (Test-Path -LiteralPath $RequiredPath -PathType Leaf)) {
        throw "Required trained artifact is missing: $RequiredPath"
    }
}
$env:ASTROVET_SSL_CHECKPOINT = $SslCheckpoint
$env:ASTROVET_FUSION_MODEL = $FusionModel
$env:PYTHONPATH = (Join-Path $ProjectRoot 'src') + $(if ($env:PYTHONPATH) { ";$env:PYTHONPATH" })
Set-Location -LiteralPath $ProjectRoot
Write-Host "Starting ASTROVET with V5 and optional V7 Feedback for matched events. Other inputs use the light-curve model."
Write-Host "Scores are for human review and are not population-wide planet probabilities."
Write-Host "Dashboard: http://127.0.0.1:$Port/"
& py -3.11 -m astrovet.cli ui --host 127.0.0.1 --port $Port
