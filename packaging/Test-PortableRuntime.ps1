[CmdletBinding()]
param(
    [string]$PackageRoot,
    [switch]$RequireInference,
    [switch]$RequireCuda,
    [switch]$ProbeBackend
)

Set-StrictMode -Version Latest
$ErrorActionPreference = "Stop"

$scriptRoot = Split-Path -Parent $MyInvocation.MyCommand.Path
if (-not $PackageRoot) {
    $PackageRoot = if ((Split-Path -Leaf $scriptRoot) -eq "tools") {
        Split-Path -Parent $scriptRoot
    } else {
        Split-Path -Parent $scriptRoot
    }
}
$PackageRoot = [IO.Path]::GetFullPath($PackageRoot)
$python = Join-Path $PackageRoot "runtime\python\python.exe"
$healthScript = Join-Path $scriptRoot "runtime_health.py"
if (-not (Test-Path -LiteralPath $python -PathType Leaf)) {
    throw "Portable Python was not found: $python"
}
if (-not (Test-Path -LiteralPath $healthScript -PathType Leaf)) {
    throw "Runtime health script was not found: $healthScript"
}

$arguments = @($healthScript, "--package-root", $PackageRoot)
if ($RequireInference) { $arguments += "--require-inference" }
if ($RequireCuda) { $arguments += "--require-cuda" }
if ($ProbeBackend) { $arguments += "--probe-backend" }

$env:PYTHONNOUSERSITE = "1"
$env:PYTHONDONTWRITEBYTECODE = "1"
& $python @arguments
exit $LASTEXITCODE

