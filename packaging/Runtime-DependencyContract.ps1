Set-StrictMode -Version Latest

$RuntimeDependencyContractVersion = "2026-08-12.2"
$RequiredComfyKitchenVersion = "0.2.28"
$RequiredSageAttentionVersion = "2.2.0+cu130torch2.10.0andhigher.post6"
$ForbiddenRuntimeDistributions = @("gradio", "gradio-client", "comfy", "comfyui")
$InferenceRuntimeDistributions = @(
    "accelerate",
    "comfy-kitchen",
    "diffusers",
    "librosa",
    "mmgp",
    "numpy",
    "optimum-quanto",
    "safetensors",
    "sageattention",
    "sentencepiece",
    "soundfile",
    "torch",
    "torchaudio",
    "torchvision",
    "transformers",
    "triton",
    "triton-windows"
)

function Get-RuntimeRequirementsFingerprint {
    param(
        [Parameter(Mandatory = $true)][string]$ScriptRoot,
        [ValidateSet("Base", "Inference")][string]$DependencySet = "Inference"
    )

    $repoRoot = Split-Path -Parent $ScriptRoot
    $files = @(
        (Join-Path $ScriptRoot "requirements-base.txt")
    )
    if ($DependencySet -eq "Inference") {
        $files += @(
            (Join-Path $ScriptRoot "requirements-inference.txt"),
            (Join-Path $repoRoot "engine\requirements-runtime.txt")
        )
    }

    $payload = [Text.StringBuilder]::new()
    [void]$payload.Append("contract=").Append($RuntimeDependencyContractVersion).Append("`n")
    [void]$payload.Append("dependencySet=").Append($DependencySet.ToLowerInvariant()).Append("`n")
    foreach ($path in $files) {
        if (-not (Test-Path -LiteralPath $path -PathType Leaf)) {
            throw "Runtime requirements file is missing: $path"
        }
        $relative = [IO.Path]::GetFullPath($path).Substring([IO.Path]::GetFullPath($repoRoot).Length).TrimStart('\', '/').Replace('\', '/')
        $hash = (Get-FileHash -LiteralPath $path -Algorithm SHA256).Hash.ToLowerInvariant()
        [void]$payload.Append($relative).Append("=").Append($hash).Append("`n")
    }

    $sha256 = [Security.Cryptography.SHA256]::Create()
    try {
        $bytes = [Text.Encoding]::UTF8.GetBytes($payload.ToString())
        return ([BitConverter]::ToString($sha256.ComputeHash($bytes))).Replace("-", "").ToLowerInvariant()
    } finally {
        $sha256.Dispose()
    }
}

function Get-RuntimeManifestValue {
    param([object]$Manifest, [string]$Name)
    if ($null -eq $Manifest) { return $null }
    $property = $Manifest.PSObject.Properties[$Name]
    if ($null -eq $property) { return $null }
    return $property.Value
}

function Get-RuntimeDistributionMap {
    param([Parameter(Mandatory = $true)][string]$RuntimeRoot)

    $sitePackages = Join-Path $RuntimeRoot "Lib\site-packages"
    if (-not (Test-Path -LiteralPath $sitePackages -PathType Container)) {
        return @{}
    }
    $distributions = @{}
    foreach ($metadataDirectory in Get-ChildItem -LiteralPath $sitePackages -Directory -Filter "*.dist-info" -ErrorAction SilentlyContinue) {
        $name = $null
        $version = $null
        $metadataPath = Join-Path $metadataDirectory.FullName "METADATA"
        if (Test-Path -LiteralPath $metadataPath -PathType Leaf) {
            foreach ($line in Get-Content -LiteralPath $metadataPath -Encoding UTF8) {
                if (-not $name -and $line -match '^Name:\s*(.+)$') { $name = $Matches[1].Trim(); continue }
                if (-not $version -and $line -match '^Version:\s*(.+)$') { $version = $Matches[1].Trim(); continue }
                if ($name -and $version) { break }
            }
        }
        if (-not $name) { $name = $metadataDirectory.Name -replace '-[^-]+\.dist-info$', '' }
        $normalized = $name.ToLowerInvariant() -replace '[-_.]+', '-'
        $distributions[$normalized] = $version
    }
    return $distributions
}

function Get-PinnedRequirementMap {
    param([Parameter(Mandatory = $true)][string[]]$Paths)

    $requirements = @{}
    foreach ($path in $Paths) {
        if (-not (Test-Path -LiteralPath $path -PathType Leaf)) {
            throw "Runtime requirements file is missing: $path"
        }
        foreach ($rawLine in Get-Content -LiteralPath $path -Encoding UTF8) {
            $line = ($rawLine -split '\s+#', 2)[0].Trim()
            if (-not $line -or $line.StartsWith('#') -or $line.StartsWith('-')) { continue }
            if ($line -notmatch '^([A-Za-z0-9_.-]+)(?:\[[^\]]+\])?==([^\s;]+)$') {
                throw "Runtime requirement must use an exact version pin: $line"
            }
            $name = $Matches[1].ToLowerInvariant() -replace '[-_.]+', '-'
            $version = $Matches[2]
            if ($requirements.ContainsKey($name) -and [string]$requirements[$name] -ne $version) {
                throw "Runtime requirement has conflicting exact pins: $name"
            }
            $requirements[$name] = $version
        }
    }
    return $requirements
}

function Get-ExpectedRuntimeDistributionMap {
    param(
        [Parameter(Mandatory = $true)][string]$ScriptRoot,
        [ValidateSet("Base", "Inference")][string]$DependencySet = "Inference"
    )

    $paths = @((Join-Path $ScriptRoot "requirements-base.txt"))
    if ($DependencySet -eq "Inference") {
        $paths += Join-Path (Split-Path -Parent $ScriptRoot) "engine\requirements-runtime.txt"
    }
    $requirements = Get-PinnedRequirementMap -Paths $paths
    if ($DependencySet -eq "Inference") {
        $requirements["sageattention"] = $RequiredSageAttentionVersion
    }
    return $requirements
}

function Test-RuntimePackageContract {
    param(
        [Parameter(Mandatory = $true)][string]$RuntimeRoot,
        [Parameter(Mandatory = $true)][string]$ScriptRoot,
        [ValidateSet("Base", "Inference")][string]$DependencySet = "Inference"
    )

    $distributions = Get-RuntimeDistributionMap -RuntimeRoot $RuntimeRoot
    foreach ($name in $ForbiddenRuntimeDistributions) {
        $normalized = $name.ToLowerInvariant() -replace '[-_.]+', '-'
        if ($distributions.ContainsKey($normalized)) { return $false }
    }
    $expected = Get-ExpectedRuntimeDistributionMap -ScriptRoot $ScriptRoot -DependencySet $DependencySet
    foreach ($name in $expected.Keys) {
        if (-not $distributions.ContainsKey($name) -or
            [string]$distributions[$name] -ne [string]$expected[$name]) {
            return $false
        }
    }
    if ($DependencySet -eq "Base") {
        foreach ($name in $InferenceRuntimeDistributions) {
            $normalized = $name.ToLowerInvariant() -replace '[-_.]+', '-'
            if ($distributions.ContainsKey($normalized)) { return $false }
        }
        return $true
    }
    return $true
}

function Remove-StagedPythonArtifacts {
    param([Parameter(Mandatory = $true)][string]$RuntimeRoot)

    $RuntimeRoot = [IO.Path]::GetFullPath($RuntimeRoot)
    if (-not (Test-Path -LiteralPath $RuntimeRoot -PathType Container)) {
        throw "Python runtime root is missing: $RuntimeRoot"
    }

    # The standard-library venv helpers are not needed by the packaged app and
    # can contain host-specific activation scripts, so omit them from releases.
    $excludedDirectoryNames = @("__pycache__", ".pytest_cache", "test", "tests", "venv")
    $preservedRuntimeScripts = @("ninja.exe")
    $unneededRuntimePaths = @(
        "Lib/site-packages/accelerate/test_utils",
        "Lib/site-packages/annotated_types/test_cases.py",
        "Lib/site-packages/numpy/conftest.py",
        "Lib/site-packages/numpy/distutils/checks/test_flags.c",
        "Lib/site-packages/transformers/testing_utils.py",
        "tcl/tix8.4.3/demos"
    )
    $scriptsRoot = [IO.Path]::GetFullPath((Join-Path $RuntimeRoot "Scripts"))
    $provenanceFiles = @(
        Get-ChildItem -LiteralPath $RuntimeRoot -Recurse -File -Force -ErrorAction SilentlyContinue |
            Where-Object { $_.Name -ieq "direct_url.json" }
    )
    $candidateFiles = @(
        Get-ChildItem -LiteralPath $RuntimeRoot -Recurse -File -Force -ErrorAction SilentlyContinue |
            Where-Object {
                $relativePath = $_.FullName.Substring($RuntimeRoot.Length).TrimStart('\', '/').Replace('\', '/')
                $isInExcludedDirectory = @($relativePath -split '/' | Where-Object { $_ -in $excludedDirectoryNames }).Count -gt 0
                $isUnneededRuntimeScript = [IO.Path]::GetFullPath($_.DirectoryName) -eq $scriptsRoot -and
                    $_.Name.ToLowerInvariant() -notin $preservedRuntimeScripts
                $_.Extension -in @(".pyc", ".pyo") -or
                $_.Name -ieq "direct_url.json" -or
                $isUnneededRuntimeScript -or
                $isInExcludedDirectory
            }
    )
    $removedBytes = 0
    if ($candidateFiles.Count) {
        $removedBytes = [Int64](($candidateFiles | Measure-Object -Property Length -Sum).Sum)
    }
    $candidateFiles |
        Where-Object { Test-Path -LiteralPath $_.FullName -PathType Leaf } |
        Remove-Item -Force

    foreach ($relativePath in $unneededRuntimePaths) {
        $path = Join-Path $RuntimeRoot ($relativePath.Replace('/', '\'))
        if (Test-Path -LiteralPath $path) {
            Remove-Item -LiteralPath $path -Recurse -Force
        }
    }

    $numpyTestingUtils = Join-Path $RuntimeRoot "Lib\site-packages\numpy\testing\_private\utils.py"
    if (Test-Path -LiteralPath $numpyTestingUtils -PathType Leaf) {
        $source = Get-Content -LiteralPath $numpyTestingUtils -Raw -Encoding UTF8
        $privateImport = "from numpy._core.tests._natype import pd_NA"
        $publicReplacement = "pd_NA = object()"
        if ($source -match [regex]::Escape($privateImport)) {
            $source = $source.Replace($privateImport, $publicReplacement)
            Set-Content -LiteralPath $numpyTestingUtils -Value $source -Encoding UTF8 -NoNewline
        } elseif ($source -notmatch [regex]::Escape($publicReplacement)) {
            throw "NumPy testing compatibility import was not found or already patched as expected: $numpyTestingUtils"
        }
    }

    $excludedDirectories = @(
        Get-ChildItem -LiteralPath $RuntimeRoot -Recurse -Directory -Force -ErrorAction SilentlyContinue |
            Where-Object {
                $_.Name -in $excludedDirectoryNames
            } |
            Sort-Object { $_.FullName.Length }
    )
    foreach ($directory in $excludedDirectories) {
        if (Test-Path -LiteralPath $directory.FullName -PathType Container) {
            Remove-Item -LiteralPath $directory.FullName -Recurse -Force
        }
    }
    $embeddedSbomDirectories = @(
        Get-ChildItem -LiteralPath $RuntimeRoot -Recurse -Directory -Force -ErrorAction SilentlyContinue |
            Where-Object { $_.Name -ieq "sboms" -and $_.Parent.Name -like "*.dist-info" } |
            Sort-Object { $_.FullName.Length } -Descending
    )
    foreach ($directory in $embeddedSbomDirectories) {
        if (Test-Path -LiteralPath $directory.FullName -PathType Container) {
            Remove-Item -LiteralPath $directory.FullName -Recurse -Force
        }
    }
    $provenanceFiles | Where-Object { Test-Path -LiteralPath $_.FullName -PathType Leaf } | Remove-Item -Force
    Get-ChildItem -LiteralPath $RuntimeRoot -Recurse -File -Force -ErrorAction SilentlyContinue |
        Where-Object { $_.Extension -in @(".pyc", ".pyo") } |
        Remove-Item -Force

    $requirementsPath = Join-Path $RuntimeRoot "requirements-installed.txt"
    $installed = Get-RuntimeDistributionMap -RuntimeRoot $RuntimeRoot
    @($installed.Keys | Sort-Object | ForEach-Object { "$_==$($installed[$_])" }) |
        Set-Content -LiteralPath $requirementsPath -Encoding Ascii

    $remaining = @(
        Get-ChildItem -LiteralPath $RuntimeRoot -Recurse -Force -ErrorAction SilentlyContinue |
            Where-Object {
                ($_.Name -in $excludedDirectoryNames) -or
                $_.Name -ieq "direct_url.json" -or
                ($_.PSIsContainer -and $_.Name -ieq "sboms" -and $_.Parent.Name -like "*.dist-info") -or
                (-not $_.PSIsContainer -and
                    [IO.Path]::GetFullPath($_.DirectoryName) -eq $scriptsRoot -and
                    $_.Name.ToLowerInvariant() -notin $preservedRuntimeScripts) -or
                (-not $_.PSIsContainer -and $_.Extension -in @(".pyc", ".pyo"))
            }
    )
    if ($remaining.Count) {
        throw "Python runtime pruning left forbidden artifacts: $($remaining[0].FullName)"
    }

    Write-Host ("Pruned {0} runtime files ({1:N1} MiB)." -f $candidateFiles.Count, ($removedBytes / 1MB))
}

function Test-CachedPythonRuntime {
    param(
        [Parameter(Mandatory = $true)][string]$RuntimeRoot,
        [Parameter(Mandatory = $true)][string]$ScriptRoot,
        [ValidateSet("Base", "Inference")][string]$DependencySet = "Inference",
        [string]$SageAttentionWheel,
        [switch]$SkipRuntimeProbe
    )

    $pythonExe = Join-Path $RuntimeRoot "python.exe"
    $manifestPath = Join-Path $RuntimeRoot "runtime-manifest.json"
    if (-not (Test-Path -LiteralPath $pythonExe -PathType Leaf) -or
        -not (Test-Path -LiteralPath $manifestPath -PathType Leaf)) {
        return $false
    }
    if (@(Get-ChildItem -LiteralPath $RuntimeRoot -Recurse -File -Force -Filter "direct_url.json" -ErrorAction SilentlyContinue).Count -or
        @(Get-ChildItem -LiteralPath $RuntimeRoot -Recurse -Directory -Force -Filter "sboms" -ErrorAction SilentlyContinue |
            Where-Object { $_.Parent.Name -like "*.dist-info" }).Count) {
        return $false
    }
    $installedRequirementsPath = Join-Path $RuntimeRoot "requirements-installed.txt"
    if (-not (Test-Path -LiteralPath $installedRequirementsPath -PathType Leaf) -or
        (Get-Content -LiteralPath $installedRequirementsPath -Raw -Encoding Ascii) -match '(?i)(?:[a-z]:[\\/]|(?:path\+)?file:///[a-z]:)') {
        return $false
    }

    try {
        $manifest = Get-Content -LiteralPath $manifestPath -Raw -Encoding UTF8 | ConvertFrom-Json
        $expectedFingerprint = Get-RuntimeRequirementsFingerprint -ScriptRoot $ScriptRoot -DependencySet $DependencySet
    } catch {
        return $false
    }
    if ([string](Get-RuntimeManifestValue $manifest "dependencySet") -ne $DependencySet.ToLowerInvariant() -or
        [string](Get-RuntimeManifestValue $manifest "dependencyContractVersion") -ne $RuntimeDependencyContractVersion -or
        [string](Get-RuntimeManifestValue $manifest "requirementsSha256") -ne $expectedFingerprint) {
        return $false
    }

    if ($SageAttentionWheel) {
        $expectedWheel = Split-Path -Leaf $SageAttentionWheel
        if ([string](Get-RuntimeManifestValue $manifest "sageAttentionWheel") -ne $expectedWheel) {
            return $false
        }
    }

    if (-not (Test-RuntimePackageContract `
        -RuntimeRoot $RuntimeRoot `
        -ScriptRoot $ScriptRoot `
        -DependencySet $DependencySet)) {
        return $false
    }

    if ($DependencySet -eq "Inference" -and -not $SkipRuntimeProbe) {
        $probe = @"
import importlib.metadata as metadata
import importlib.util
import comfy_kitchen
import numpy as np
import scipy.sparse
import sageattention
from transformers import AutoModelForCausalLM
probe = np.asarray([1.0, 2.0], dtype=np.float32)
assert importlib.util.find_spec('comfy_kitchen') is not None
assert metadata.version('comfy-kitchen') == '$RequiredComfyKitchenVersion'
assert importlib.util.find_spec('sageattention') is not None
assert metadata.version('sageattention') == '$RequiredSageAttentionVersion'
assert AutoModelForCausalLM.__name__ == 'AutoModelForCausalLM'
assert probe.shape == (2,)
assert probe.dtype == np.dtype('float32')
"@
        & $pythonExe -c $probe *> $null
        if ($LASTEXITCODE -ne 0) { return $false }
    }
    return $true
}

function Assert-CachedPythonRuntime {
    param(
        [Parameter(Mandatory = $true)][string]$RuntimeRoot,
        [Parameter(Mandatory = $true)][string]$ScriptRoot,
        [ValidateSet("Base", "Inference")][string]$DependencySet = "Inference",
        [string]$SageAttentionWheel,
        [switch]$SkipRuntimeProbe
    )

    if ($DependencySet -eq "Base" -and $SageAttentionWheel) {
        throw "A Base/Core runtime cannot declare a SageAttention wheel."
    }
    if (-not (Test-CachedPythonRuntime `
        -RuntimeRoot $RuntimeRoot `
        -ScriptRoot $ScriptRoot `
        -DependencySet $DependencySet `
        -SageAttentionWheel $SageAttentionWheel `
        -SkipRuntimeProbe:$SkipRuntimeProbe)) {
        throw "Python runtime does not match the required $DependencySet dependency contract: $RuntimeRoot"
    }
}
