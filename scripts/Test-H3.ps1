[CmdletBinding()]
param(
    [ValidateSet('all', 'backend', 'engine', 'scripts')]
    [string]$Suite = 'all',
    [switch]$CollectOnly,
    [switch]$KeepTemp
)

Set-StrictMode -Version Latest
$ErrorActionPreference = 'Stop'

$root = (Resolve-Path (Join-Path $PSScriptRoot '..')).Path
$python = Join-Path $root '.venv-h3\Scripts\python.exe'
$runtimeSitePackages = $env:H3_TEST_RUNTIME_SITE_PACKAGES
if (-not $runtimeSitePackages) {
    $bundledRuntimeSitePackages = Join-Path $root 'H3 minmax\runtime\python\Lib\site-packages'
    if (Test-Path -LiteralPath $bundledRuntimeSitePackages -PathType Container) {
        $runtimeSitePackages = $bundledRuntimeSitePackages
    }
}
$node = (Get-Command node -ErrorAction Stop).Source
$pytestTempHelper = Join-Path $PSScriptRoot 'pytest-temp.mjs'
if (-not (Test-Path -LiteralPath $python -PathType Leaf)) {
    throw "Python 3.11 test environment was not found: $python"
}
if (-not (Test-Path -LiteralPath $pytestTempHelper -PathType Leaf)) {
    throw "Pytest temporary-directory helper was not found: $pytestTempHelper"
}

function Invoke-NativeCommand {
    param(
        [Parameter(Mandatory = $true)]
        [string]$FilePath,
        [Parameter(Mandatory = $true)]
        [string[]]$Arguments,
        [switch]$CaptureOutput,
        [switch]$SuppressOutput
    )

    $savedPreference = $ErrorActionPreference
    $ErrorActionPreference = 'Continue'
    try {
        if ($CaptureOutput) {
            $output = @(& $FilePath @Arguments 2>&1)
        } elseif ($SuppressOutput) {
            & $FilePath @Arguments *> $null
            $output = @()
        } else {
            $nativeOutput = @(& $FilePath @Arguments 2>&1)
            foreach ($line in $nativeOutput) {
                Write-Host $line.ToString()
            }
            $output = @()
        }
        $code = $LASTEXITCODE
    } finally {
        $ErrorActionPreference = $savedPreference
    }

    return [pscustomobject]@{
        ExitCode = $code
        Output = @($output | ForEach-Object { $_.ToString() })
    }
}

$versionProbe = Invoke-NativeCommand -FilePath $python -Arguments @(
    '-B', '-c', "import sys; print('.'.join(map(str, sys.version_info[:3])))"
) -CaptureOutput
$pythonVersion = ($versionProbe.Output -join "`n").Trim()
if ($versionProbe.ExitCode -ne 0 -or -not $pythonVersion.StartsWith('3.11.')) {
    throw "H3 tests require CPython 3.11; found '$pythonVersion' at $python"
}

$pytestProbe = Invoke-NativeCommand -FilePath $python -Arguments @('-B', '-c', 'import pytest') -SuppressOutput
if ($pytestProbe.ExitCode -ne 0) {
    throw "pytest is not installed in $python"
}

$suites = if ($Suite -eq 'all') { @('backend', 'engine', 'scripts') } else { @($Suite) }
if ($suites -contains 'backend') {
    $asyncioProbe = Invoke-NativeCommand -FilePath $python -Arguments @('-B', '-c', 'import pytest_asyncio') -SuppressOutput
    if ($asyncioProbe.ExitCode -ne 0) {
        throw "Backend tests require pytest-asyncio. Install the backend test extra in $python before running them."
    }
}

if (-not $env:LOCALAPPDATA) {
    throw 'LOCALAPPDATA is required for the external pytest temporary directory.'
}

$runId = [guid]::NewGuid().ToString('N')
$tempCreate = Invoke-NativeCommand -FilePath $node -Arguments @($pytestTempHelper, 'create', $runId) -CaptureOutput
if ($tempCreate.ExitCode -ne 0) {
    throw "Could not create a safe external pytest directory: $($tempCreate.Output -join "`n")"
}
$runRoot = ($tempCreate.Output -join "`n").Trim()

$originalLocation = Get-Location
$originalPythonPath = [Environment]::GetEnvironmentVariable('PYTHONPATH', 'Process')
$originalBytecode = [Environment]::GetEnvironmentVariable('PYTHONDONTWRITEBYTECODE', 'Process')
$originalPytestAddopts = [Environment]::GetEnvironmentVariable('PYTEST_ADDOPTS', 'Process')
$originalPluginAutoload = [Environment]::GetEnvironmentVariable('PYTEST_DISABLE_PLUGIN_AUTOLOAD', 'Process')
$originalPytestPlugins = [Environment]::GetEnvironmentVariable('PYTEST_PLUGINS', 'Process')
$exitCode = 0

Write-Host "[pytest] Python $pythonVersion"
Write-Host "[pytest] Temporary root: $runRoot"

try {
    $env:PYTHONDONTWRITEBYTECODE = '1'
    $env:PYTEST_DISABLE_PLUGIN_AUTOLOAD = '1'
    Remove-Item Env:PYTEST_ADDOPTS -ErrorAction SilentlyContinue
    Remove-Item Env:PYTEST_PLUGINS -ErrorAction SilentlyContinue

    foreach ($name in $suites) {
        $suiteRoot = Join-Path $root $name
        $suiteTemp = Join-Path $runRoot $name

        if ($name -eq 'engine') {
            $enginePythonPath = [Collections.Generic.List[string]]::new()
            if ($runtimeSitePackages -and (Test-Path -LiteralPath $runtimeSitePackages -PathType Container)) {
                $enginePythonPath.Add([IO.Path]::GetFullPath($runtimeSitePackages))
            }
            $enginePythonPath.Add((Join-Path $root 'engine'))
            $enginePythonPath.Add((Join-Path $root 'backend'))
            $env:PYTHONPATH = $enginePythonPath -join [IO.Path]::PathSeparator
        } else {
            Remove-Item Env:PYTHONPATH -ErrorAction SilentlyContinue
        }

        $arguments = @(
            '-B',
            '-m', 'pytest',
            '-p', 'no:cacheprovider',
            '--strict-markers',
            '--basetemp', $suiteTemp
        )
        if ($name -eq 'backend') {
            $arguments += @('-p', 'pytest_asyncio.plugin')
        }
        if ($CollectOnly) {
            $arguments += '--collect-only'
        }
        $arguments += 'tests'

        Write-Host "[pytest] Running $name in a dedicated process"
        $suiteExitCode = 1
        Push-Location $suiteRoot
        try {
            $suiteResult = Invoke-NativeCommand -FilePath $python -Arguments $arguments
            $suiteExitCode = $suiteResult.ExitCode
        } finally {
            Pop-Location
        }

        if ($suiteExitCode -ne 0) {
            $exitCode = $suiteExitCode
            break
        }
    }
} finally {
    Set-Location $originalLocation

    if ($null -eq $originalPythonPath) {
        Remove-Item Env:PYTHONPATH -ErrorAction SilentlyContinue
    } else {
        $env:PYTHONPATH = $originalPythonPath
    }
    if ($null -eq $originalBytecode) {
        Remove-Item Env:PYTHONDONTWRITEBYTECODE -ErrorAction SilentlyContinue
    } else {
        $env:PYTHONDONTWRITEBYTECODE = $originalBytecode
    }
    if ($null -eq $originalPytestAddopts) {
        Remove-Item Env:PYTEST_ADDOPTS -ErrorAction SilentlyContinue
    } else {
        $env:PYTEST_ADDOPTS = $originalPytestAddopts
    }
    if ($null -eq $originalPluginAutoload) {
        Remove-Item Env:PYTEST_DISABLE_PLUGIN_AUTOLOAD -ErrorAction SilentlyContinue
    } else {
        $env:PYTEST_DISABLE_PLUGIN_AUTOLOAD = $originalPluginAutoload
    }
    if ($null -eq $originalPytestPlugins) {
        Remove-Item Env:PYTEST_PLUGINS -ErrorAction SilentlyContinue
    } else {
        $env:PYTEST_PLUGINS = $originalPytestPlugins
    }

    if ($KeepTemp) {
        Write-Host "[pytest] Kept temporary files: $runRoot"
    } else {
        $cleanupFailed = $false
        $cleanupReport = ''
        try {
            $tempCleanup = Invoke-NativeCommand -FilePath $node -Arguments @($pytestTempHelper, 'cleanup', $runId) -CaptureOutput
            if ($tempCleanup.ExitCode -ne 0) {
                $cleanupFailed = $true
                $cleanupReport = $tempCleanup.Output -join "`n"
            }
        } catch {
            $cleanupFailed = $true
            $cleanupReport = $_.Exception.Message
        }

        if ($cleanupFailed) {
            Write-Warning "Could not safely remove pytest temporary files for run '$runId'. Temporary files were retained. Helper report:`n$cleanupReport"
            if ($exitCode -eq 0) {
                $exitCode = 2
                Write-Warning '[pytest] Tests passed, but safe temporary cleanup failed; returning exit code 2.'
            } else {
                Write-Warning "[pytest] Preserving pytest exit code $exitCode despite the cleanup failure."
            }
        }
    }
}

exit $exitCode
