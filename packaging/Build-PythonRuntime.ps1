[CmdletBinding()]
param(
    [Parameter(Mandatory = $true)]
    [string]$Destination,

    [ValidateSet("Base", "Inference")]
    [string]$DependencySet = "Inference",

    [string]$PythonArchive,
    [string]$PythonArchiveSha256,
    [string]$GetPipScript,
    [string]$Wheelhouse,
    [string]$SageAttentionWheel,
    [switch]$Offline,
    [switch]$Force
)

Set-StrictMode -Version Latest
$ErrorActionPreference = "Stop"

$PythonVersion = "3.11.14"
$PythonBuildRelease = "20251014"
$PythonArchiveName = "cpython-$PythonVersion+$PythonBuildRelease-x86_64-pc-windows-msvc-install_only_stripped.tar.gz"
$PythonArchiveUrl = "https://github.com/astral-sh/python-build-standalone/releases/download/$PythonBuildRelease/cpython-$PythonVersion%2B$PythonBuildRelease-x86_64-pc-windows-msvc-install_only_stripped.tar.gz"
$PinnedPythonArchiveSha256 = "c2a7b0bb86eb9f1cc094a01bdabef7ddc77f89f8e45161fa7819f2b4a7ba7bc1"
$GetPipUrl = "https://bootstrap.pypa.io/pip/3.11/get-pip.py"
$PipVersion = "25.1.1"
$SetuptoolsVersion = "80.9.0"
$WheelVersion = "0.45.1"
$ScriptRoot = Split-Path -Parent $MyInvocation.MyCommand.Path
$CacheRoot = Join-Path $ScriptRoot ".cache"
. (Join-Path $ScriptRoot "Runtime-DependencyContract.ps1")
$requirementsSha256 = Get-RuntimeRequirementsFingerprint -ScriptRoot $ScriptRoot -DependencySet $DependencySet

function Invoke-Native {
    param(
        [Parameter(Mandatory = $true)][string]$FilePath,
        [Parameter(ValueFromRemainingArguments = $true)][string[]]$Arguments
    )
    & $FilePath @Arguments
    if ($LASTEXITCODE -ne 0) {
        throw "Command failed with exit code ${LASTEXITCODE}: $FilePath $($Arguments -join ' ')"
    }
}

function Get-Download {
    param(
        [Parameter(Mandatory = $true)][string]$Uri,
        [Parameter(Mandatory = $true)][string]$Path
    )
    if (Test-Path -LiteralPath $Path -PathType Leaf) {
        return
    }
    if ($Offline) {
        throw "Offline mode cannot download $Uri. Supply the artifact explicitly."
    }
    New-Item -ItemType Directory -Force -Path (Split-Path -Parent $Path) | Out-Null
    Write-Host "Downloading $Uri"
    Invoke-WebRequest -UseBasicParsing -Uri $Uri -OutFile $Path
}

function Assert-Sha256 {
    param(
        [Parameter(Mandatory = $true)][string]$Path,
        [string]$Expected
    )
    $actual = (Get-FileHash -LiteralPath $Path -Algorithm SHA256).Hash.ToLowerInvariant()
    if ($Expected -and $actual -ne $Expected.ToLowerInvariant()) {
        throw "SHA256 mismatch for $Path. Expected $Expected, got $actual."
    }
    return $actual
}

if (-not [Environment]::Is64BitOperatingSystem) {
    throw "The portable runtime requires 64-bit Windows."
}

$destinationPath = [IO.Path]::GetFullPath($Destination)
if (Test-Path -LiteralPath $destinationPath) {
    if (-not $Force) {
        throw "Destination already exists: $destinationPath. Use -Force to rebuild it."
    }
    if ((Split-Path -Leaf $destinationPath).Length -lt 3) {
        throw "Refusing to remove an unsafe destination path: $destinationPath"
    }
    Remove-Item -LiteralPath $destinationPath -Recurse -Force
}
New-Item -ItemType Directory -Force -Path $destinationPath, $CacheRoot | Out-Null

if (-not $PythonArchive) {
    $PythonArchive = Join-Path $CacheRoot $PythonArchiveName
    Get-Download -Uri $PythonArchiveUrl -Path $PythonArchive
}
if (-not (Test-Path -LiteralPath $PythonArchive -PathType Leaf)) {
    throw "Python archive not found: $PythonArchive"
}
$expectedArchiveHash = if ($PythonArchiveSha256) { $PythonArchiveSha256 } else { $PinnedPythonArchiveSha256 }
$archiveHash = Assert-Sha256 -Path $PythonArchive -Expected $expectedArchiveHash
$tar = (Get-Command tar.exe -ErrorAction SilentlyContinue).Source
if (-not $tar) {
    throw "Windows tar.exe is required to extract the pinned CPython runtime."
}
$extractRoot = Join-Path $CacheRoot ("extract-" + [Guid]::NewGuid().ToString("N"))
New-Item -ItemType Directory -Force -Path $extractRoot | Out-Null
try {
    Invoke-Native $tar -xzf $PythonArchive -C $extractRoot
    $extractedPython = Join-Path $extractRoot "python"
    if (-not (Test-Path -LiteralPath (Join-Path $extractedPython "python.exe") -PathType Leaf)) {
        throw "The archive is not the pinned python-build-standalone install-only artifact."
    }
    Copy-Item -Path (Join-Path $extractedPython "*") -Destination $destinationPath -Recurse -Force
} finally {
    Remove-Item -LiteralPath $extractRoot -Recurse -Force -ErrorAction SilentlyContinue
}

$pythonExe = Join-Path $destinationPath "python.exe"
$pthFile = Join-Path $destinationPath "python311._pth"
$pthEntries = @(
    "python311.zip"
    "."
    "DLLs"
    "Lib"
    "Lib\site-packages"
)
Set-Content -LiteralPath $pthFile -Value $pthEntries -Encoding Ascii

$env:PYTHONNOUSERSITE = "1"
$env:PIP_DISABLE_PIP_VERSION_CHECK = "1"
$env:PIP_NO_INPUT = "1"
& $pythonExe -m pip --version *> $null
if ($LASTEXITCODE -ne 0) {
    if (-not $GetPipScript) {
        $GetPipScript = Join-Path $CacheRoot "get-pip-3.11.py"
        Get-Download -Uri $GetPipUrl -Path $GetPipScript
    }
    if (-not (Test-Path -LiteralPath $GetPipScript -PathType Leaf)) {
        throw "pip is absent and get-pip.py was not found: $GetPipScript"
    }
    Invoke-Native $pythonExe $GetPipScript "pip==$PipVersion" "setuptools==$SetuptoolsVersion" "wheel==$WheelVersion" --no-warn-script-location
} else {
    Invoke-Native $pythonExe -m pip install "pip==$PipVersion" "setuptools==$SetuptoolsVersion" "wheel==$WheelVersion" --no-warn-script-location --only-binary=:all:
}

$pipCommon = @("-m", "pip", "install", "--no-warn-script-location", "--only-binary=:all:")
if ($Offline) {
    if (-not $Wheelhouse -or -not (Test-Path -LiteralPath $Wheelhouse -PathType Container)) {
        throw "Offline dependency installation requires -Wheelhouse."
    }
    $pipCommon += @("--no-index", "--find-links", [IO.Path]::GetFullPath($Wheelhouse))
}

$baseRequirements = Join-Path $ScriptRoot "requirements-base.txt"
Invoke-Native $pythonExe @pipCommon --requirement $baseRequirements

if ($DependencySet -eq "Inference") {
    $inferenceRequirements = Join-Path $ScriptRoot "requirements-inference.txt"
    Invoke-Native $pythonExe @pipCommon --requirement $inferenceRequirements
    if ($SageAttentionWheel) {
        if (-not (Test-Path -LiteralPath $SageAttentionWheel -PathType Leaf)) {
            throw "SageAttention wheel not found: $SageAttentionWheel"
        }
        $sageWheelName = Split-Path -Leaf $SageAttentionWheel
        if (
            $sageWheelName -notmatch '^sageattention-2\.2\.0\+cu130torch2\.10\.0andhigher\.post(?<Post>\d+)-cp310-abi3-win_amd64\.whl$' -or
            [int]$Matches.Post -lt 6
        ) {
            throw (
                "H3 Studio SM120 acceleration requires the reviewed Torch 2.10 / CUDA 13 " +
                "SageAttention post6 (or newer post build) abi3 wheel; found: $sageWheelName"
            )
        }
        Invoke-Native $pythonExe @pipCommon --no-deps ([IO.Path]::GetFullPath($SageAttentionWheel))
    }
}

Invoke-Native $pythonExe -m pip check
$installedRequirements = & $pythonExe -m pip freeze --all
if ($LASTEXITCODE -ne 0) { throw "Unable to record installed Python packages." }
$installedRequirements | Set-Content -LiteralPath (Join-Path $destinationPath "requirements-installed.txt") -Encoding Ascii

$forbidden = @("gradio", "gradio_client", "comfy", "comfyui")
$sitePackages = Join-Path $destinationPath "Lib\site-packages"
foreach ($name in $forbidden) {
    $matches = Get-ChildItem -LiteralPath $sitePackages -Force -ErrorAction SilentlyContinue |
        Where-Object { $_.Name -ieq $name -or $_.Name -like "$name-*.dist-info" -or $_.Name -like "$name*.pth" }
    if ($matches) {
        throw "Forbidden runtime dependency was installed: $($matches.Name -join ', ')"
    }
}

$versionText = (& $pythonExe -c "import platform,sys; print(platform.python_version()); print(platform.architecture()[0]); print(sys.prefix)")
if ($LASTEXITCODE -ne 0 -or $versionText[0] -ne $PythonVersion -or $versionText[1] -ne "64bit") {
    throw "Portable Python self-check failed: $($versionText -join '; ')"
}

$manifest = [ordered]@{
    schemaVersion = 2
    pythonVersion = $PythonVersion
    architecture = "amd64"
    dependencySet = $DependencySet.ToLowerInvariant()
    dependencyContractVersion = $RuntimeDependencyContractVersion
    requirementsSha256 = $requirementsSha256
    pythonArchive = [ordered]@{
        file = Split-Path -Leaf $PythonArchive
        sha256 = $archiveHash
        source = if ($PythonArchive -like "$CacheRoot*") { $PythonArchiveUrl } else { "local" }
        provider = "astral-sh/python-build-standalone"
        providerRelease = $PythonBuildRelease
    }
    buildTools = [ordered]@{
        pip = $PipVersion
        setuptools = $SetuptoolsVersion
        wheel = $WheelVersion
    }
    sageAttentionWheel = if ($SageAttentionWheel) { Split-Path -Leaf $SageAttentionWheel } else { $null }
    requiredInferencePackages = if ($DependencySet -eq "Inference") {
        [ordered]@{ "comfy-kitchen" = $RequiredComfyKitchenVersion }
    } else { $null }
    createdUtc = [DateTime]::UtcNow.ToString("o")
}
$manifest | ConvertTo-Json -Depth 5 | Set-Content -LiteralPath (Join-Path $destinationPath "runtime-manifest.json") -Encoding UTF8

$healthArguments = @((Join-Path $ScriptRoot "runtime_health.py"))
if ($DependencySet -eq "Inference") { $healthArguments += "--require-inference" }
Invoke-Native $pythonExe @healthArguments
Remove-StagedPythonArtifacts -RuntimeRoot $destinationPath
Assert-CachedPythonRuntime `
    -RuntimeRoot $destinationPath `
    -ScriptRoot $ScriptRoot `
    -DependencySet $DependencySet `
    -SageAttentionWheel $SageAttentionWheel

Write-Host "Portable CPython runtime is ready: $destinationPath"
