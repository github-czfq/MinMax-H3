param(
    [string]$Manifest = (Join-Path $PSScriptRoot '..\config\models.json'),
    [string]$Destination,
    [string[]]$Only,
    [string]$Pack,
    [string]$Mode,
    [string]$HfEndpoint = $env:HF_ENDPOINT
)

$ErrorActionPreference = 'Stop'
$root = (Resolve-Path (Join-Path $PSScriptRoot '..')).Path
$python = Join-Path $root '.venv-h3\Scripts\python.exe'
if (-not (Test-Path -LiteralPath $python)) {
    $python = (Get-Command python -ErrorAction Stop).Source
}
if (-not $Destination) {
    $Destination = Join-Path $root 'data\models'
}

$arguments = @(
    (Join-Path $PSScriptRoot 'download-models.py'),
    '--manifest', $Manifest,
    '--destination', $Destination
)
foreach ($id in $Only) { $arguments += @('--only', $id) }
if ($Pack) { $arguments += @('--pack', $Pack) }
if ($Mode) { $arguments += @('--mode', $Mode) }
if ($HfEndpoint) { $arguments += @('--endpoint', $HfEndpoint) }

& $python @arguments
if ($LASTEXITCODE -ne 0) { throw "Model download failed with exit code $LASTEXITCODE" }
