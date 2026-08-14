[CmdletBinding()]
param(
    [Parameter(Mandatory = $true)][string]$ResourceRoot,
    [switch]$RequireInference,
    [switch]$RequireCuda,
    [switch]$ProbeBackend
)

Set-StrictMode -Version Latest
$ErrorActionPreference = "Stop"
$ResourceRoot = [IO.Path]::GetFullPath($ResourceRoot)
$python = Join-Path $ResourceRoot "runtime\python\python.exe"
$health = Join-Path $ResourceRoot "tools\runtime_health.py"
if (-not (Test-Path -LiteralPath $python -PathType Leaf)) { throw "Installed Python runtime is missing: $python" }
if (-not (Test-Path -LiteralPath $health -PathType Leaf)) { throw "Installed health script is missing: $health" }

$arguments = @($health, "--package-root", $ResourceRoot, "--distribution", "installed")
if ($RequireInference) { $arguments += "--require-inference" }
if ($RequireCuda) { $arguments += "--require-cuda" }
if ($ProbeBackend) { $arguments += "--probe-backend" }
& $python @arguments
exit $LASTEXITCODE
