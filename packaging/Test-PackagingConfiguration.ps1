[CmdletBinding()]
param([string]$RepoRoot)

Set-StrictMode -Version Latest
$ErrorActionPreference = "Stop"
$ScriptRoot = Split-Path -Parent $MyInvocation.MyCommand.Path
if (-not $RepoRoot) { $RepoRoot = Split-Path -Parent $ScriptRoot }
$RepoRoot = [IO.Path]::GetFullPath($RepoRoot)
$expectedVersion = "0.5.0-beta.1"

$cargoText = Get-Content -LiteralPath (Join-Path $RepoRoot "desktop\Cargo.toml") -Raw -Encoding UTF8
if ($cargoText -notmatch '(?m)^version\s*=\s*"([^\"]+)"') { throw "Unable to read desktop Cargo version." }
$cargoVersion = $Matches[1]
$tauriPath = Join-Path $RepoRoot "desktop\tauri.conf.json"
$tauriText = Get-Content -LiteralPath $tauriPath -Raw -Encoding UTF8
$tauri = $tauriText | ConvertFrom-Json
$frontend = Get-Content -LiteralPath (Join-Path $RepoRoot "app\package.json") -Raw -Encoding UTF8 | ConvertFrom-Json
foreach ($entry in @(
    [pscustomobject]@{ name = "Cargo"; value = $cargoVersion },
    [pscustomobject]@{ name = "Tauri"; value = $tauri.version },
    [pscustomobject]@{ name = "frontend"; value = $frontend.version }
)) {
    if ($entry.value -ne $expectedVersion) { throw "$($entry.name) version is $($entry.value), expected $expectedVersion" }
}

$productionPath = Join-Path $RepoRoot "desktop\tauri.prod.conf.json"
$productionText = Get-Content -LiteralPath $productionPath -Raw -Encoding UTF8
$production = $productionText | ConvertFrom-Json
if ($tauri.bundle.active -ne $false -or $production.bundle.active -ne $false) {
    throw "Tauri configs must build only the desktop executable."
}
if (($tauriText + $productionText) -match '(?i)\.install-stage|"resources"|"nsis"') {
    throw "Tauri configs must not bundle the installer stage or run a second installer toolchain."
}
if ($tauri.build.beforeBuildCommand -ne "pnpm --dir app build" -or $production.build.beforeBuildCommand -ne "pnpm --dir app build") {
    throw "Tauri build hooks must resolve the frontend from the repository working directory."
}
if ($tauri.build.beforeDevCommand -ne "pnpm --dir app dev --host 127.0.0.1 --port 1420") {
    throw "Tauri dev hook must resolve the frontend from the repository working directory."
}
$desktopCsp = [string]$tauri.app.security.csp
foreach ($directive in @("connect-src", "img-src", "media-src")) {
    $match = [regex]::Match($desktopCsp, "(?:^|;\s*)" + [regex]::Escape($directive) + "\s+([^;]+)")
    if (-not $match.Success -or $match.Groups[1].Value -notmatch [regex]::Escape("http://127.0.0.1:*")) {
        throw "Tauri CSP $directive must allow the per-launch loopback backend."
    }
}

$desktopSource = Get-Content -LiteralPath (Join-Path $RepoRoot "desktop\src\main.rs") -Raw -Encoding UTF8
foreach ($required in @("Release builds never use system Python", "Release builds never use system FFmpeg", "H3_STORAGE_MODE", "H3_LIBRARY_DIR")) {
    if ($desktopSource -notmatch [regex]::Escape($required)) { throw "Desktop release contract is missing: $required" }
}
foreach ($required in @(
    'PORTABLE_LAUNCH_MARKER',
    'Start-H3-Studio.ps1',
    'config/portable.json',
    'CREATE_NEW_CONSOLE',
    'CREATE_NO_WINDOW',
    'H3_STUDIO_LAUNCHER_PID',
    'H3_STUDIO_LAUNCHER_STARTED_FILETIME',
    'WaitForSingleObject',
    'relaunch_portable_through_launcher'
)) {
    if ($desktopSource -notmatch [regex]::Escape($required)) {
        throw "Desktop direct-launch logging contract is missing: $required"
    }
}

$portableSource = Get-Content -LiteralPath (Join-Path $ScriptRoot "Build-Portable.ps1") -Raw -Encoding UTF8
if ($portableSource -match [regex]::Escape("C:\build-machine-models")) { throw "Portable build contains a developer-machine model path." }
foreach ($required in @(
    'PortableRootDirectoryName = "H3 minmax"',
    "Invoke-ReleaseCargoBuild",
    "CARGO_ENCODED_RUSTFLAGS",
    "--remap-path-prefix",
    "--remap-path-scope",
    "strip=symbols",
    "Assert-ReleaseDesktopBinaryProvenance",
    "New-ReleaseZipArchive"
)) {
    if ($portableSource -notmatch [regex]::Escape($required)) {
        throw "Portable build is missing its reproducible release contract: $required"
    }
}
if ($portableSource -match [regex]::Escape("ZipFile]::CreateFromDirectory")) {
    throw "Portable ZIP root must not depend on the caller's stage directory name."
}
$installerSource = Get-Content -LiteralPath (Join-Path $ScriptRoot "Build-Installer.ps1") -Raw -Encoding UTF8
if ($installerSource -match '\$destination\s*=\s*Join-Path\s+\$Destination') {
    throw "Installer Python license copy must not overwrite its Destination parameter."
}
$packagingContractPath = Join-Path $ScriptRoot "Release-PackagingContract.ps1"
$packagingContractSource = Get-Content -LiteralPath $packagingContractPath -Raw -Encoding UTF8
. $packagingContractPath
$releaseContentManifestPath = Join-Path $ScriptRoot "release-content.manifest.json"
$releaseContentManifest = Get-Content -LiteralPath $releaseContentManifestPath -Raw -Encoding UTF8 | ConvertFrom-Json
$allowedRuntimeAssets = @($releaseContentManifest.allowedRuntimeAssets)
if ([int]$releaseContentManifest.schemaVersion -ne 1 -or $allowedRuntimeAssets.Count -ne 1) {
    throw "Release content manifest must contain exactly one approved runtime asset."
}
$allowedRuntimeAsset = $allowedRuntimeAssets[0]
if ([string]$allowedRuntimeAsset.path -ne "engine/h3_engine/assets/h3_silu_temb_grid.safetensors" -or
    [Int64]$allowedRuntimeAsset.bytes -ne 5510600 -or
    ([string]$allowedRuntimeAsset.sha256).ToLowerInvariant() -ne "30eb3c2cc7fb6b470d9717ff840d359313ac27cd64b705e32da1baa10f72d6a8") {
    throw "Release content manifest does not pin the required Turbo runtime asset."
}
foreach ($requiredExtension in @(".safetensors", ".ckpt", ".gguf", ".onnx", ".pt", ".pth", ".bin", ".npy", ".npz")) {
    $knownExtensions = @($releaseContentManifest.alwaysForbiddenWeightExtensions) + @($releaseContentManifest.genericWeightExtensions)
    if ($requiredExtension -notin $knownExtensions) {
        throw "Release content manifest does not reject a known model weight extension: $requiredExtension"
    }
}
if ([Int64]$releaseContentManifest.genericWeightSizeThreshold -ne 64000000) {
    throw "Release content manifest generic weight threshold changed unexpectedly."
}

function Get-ScriptParameterNames([string]$Path) {
    $tokens = $null
    $errors = $null
    $ast = [System.Management.Automation.Language.Parser]::ParseFile($Path, [ref]$tokens, [ref]$errors)
    if ($errors.Count) { throw "PowerShell parser failed for $Path`: $($errors[0].Message)" }
    return @($ast.ParamBlock.Parameters | ForEach-Object { $_.Name.VariablePath.UserPath })
}

$portableParameters = Get-ScriptParameterNames (Join-Path $ScriptRoot "Build-Portable.ps1")
$installerParameters = Get-ScriptParameterNames (Join-Path $ScriptRoot "Build-Installer.ps1")
foreach ($requiredParameter in @("StageDirectory", "OutputDirectory", "DesktopExe", "SkipDesktopBuild")) {
    if ($requiredParameter -notin $portableParameters) { throw "Portable build parameter is missing: $requiredParameter" }
    if ($requiredParameter -notin $installerParameters) { throw "Installer build parameter is missing: $requiredParameter" }
}
foreach ($requiredParameter in @("BuildDirectory", "KeepBuild")) {
    if ($requiredParameter -notin $installerParameters) { throw "Installer build parameter is missing: $requiredParameter" }
}
foreach ($retiredParameter in @("ExternalModelRoot", "ModelMirror")) {
    if ($retiredParameter -in $portableParameters) { throw "Portable build still accepts a build-machine model path: $retiredParameter" }
}

$portableOutputPreflight = $portableSource.IndexOf("Assert-PackagingOutputSetAvailable", [StringComparison]::Ordinal)
$installerOutputPreflight = $installerSource.IndexOf("Assert-PackagingOutputSetAvailable", [StringComparison]::Ordinal)
if ($portableOutputPreflight -lt 0 -or $portableOutputPreflight -gt $portableSource.IndexOf('if (-not $DesktopExe)', [StringComparison]::Ordinal) -or
    $installerOutputPreflight -lt 0 -or $installerOutputPreflight -gt $installerSource.IndexOf('if (-not $DesktopExe)', [StringComparison]::Ordinal)) {
    throw "Release output sets must be preflighted before desktop/runtime staging begins."
}
foreach ($entry in @(
    [pscustomobject]@{ name = "portable"; source = $portableSource; artifact = '$zipPath' },
    [pscustomobject]@{ name = "installer"; source = $installerSource; artifact = '$installerPath' }
)) {
    foreach ($required in @(
        'Assert-PackagingOutputSetAvailable',
        'Remove-PackagingOutputSet',
        'PACKAGE-MANIFEST.json',
        'SBOM.cdx.json',
        ($entry.artifact + '.sha256')
    )) {
        if ($entry.source -notmatch [regex]::Escape($required)) {
            throw "$($entry.name) build does not manage the complete release output set: $required"
        }
    }
}

$stagedDesktopCommand = 'Copy-Item -LiteralPath $DesktopExe -Destination (Join-Path $StageDirectory "H3-Studio.exe") -Force'
$installerDesktopIndex = $installerSource.IndexOf($stagedDesktopCommand, [StringComparison]::Ordinal)
$installerMetadataIndex = $installerSource.IndexOf('New-ReleaseMetadata.ps1', [StringComparison]::Ordinal)
if ($installerDesktopIndex -lt 0 -or $installerMetadataIndex -lt 0 -or $installerDesktopIndex -ge $installerMetadataIndex) {
    throw "Installer must place H3-Studio.exe in stage before generating release metadata."
}
if ($installerSource -notmatch [regex]::Escape('Source: "$(ConvertTo-InnoValue (Join-Path $StageDirectory ''*''))"') -or
    $installerSource -match [regex]::Escape('Source: "$(ConvertTo-InnoValue $DesktopExe)"')) {
    throw "Inno Setup must package the complete validated stage and must not inject a second desktop executable."
}
foreach ($required in @(
    '.install-stage\$PackageName',
    '.installer-build\$PackageName',
    'Initialize-PackagingOwnedDirectory',
    'Remove-PackagingOwnedDirectory -Directory $BuildDirectory',
    'Remove-PackagingOwnedDirectory -Directory $StageDirectory'
)) {
    if ($installerSource -notmatch [regex]::Escape($required)) {
        throw "Installer work-directory ownership contract is missing: $required"
    }
}

foreach ($entry in @(
    [pscustomobject]@{
        name = "portable"
        source = $portableSource
        requiredSkillTexts = @(
            'Join-Path $RepoRoot "skills\h3-personal-video-director"',
            'Join-Path $PackageRoot "skills\h3-personal-video-director"'
        )
    },
    [pscustomobject]@{
        name = "installer"
        source = $installerSource
        requiredSkillTexts = @(
            'Join-Path $RepoRoot "skills"',
            'Join-Path $StageDirectory "skills"'
        )
    }
)) {
    foreach ($required in @(
        "Release-PackagingContract.ps1",
        "release-content.manifest.json",
        "Copy-ReleaseCustomerDocuments",
        "Copy-AllowedRuntimeAssets",
        "Assert-ReleaseContentPolicy",
        "Assert-CachedPythonRuntime",
        '-SkipRuntimeProbe:$SkipHealthCheck',
        "Test-ReleaseLayout.ps1",
        '-SkipRuntimeExecution:$SkipHealthCheck'
    )) {
        if ($entry.source -notmatch [regex]::Escape($required)) {
            throw "$($entry.name) build is missing a release safety contract: $required"
        }
    }
    if ($entry.source -notmatch '(?s)if \(-not \$SkipHealthCheck\) \{.*?\}\s*& \(Join-Path \$ScriptRoot "Test-ReleaseLayout\.ps1"\)') {
        throw "$($entry.name) build must run static release-layout validation even when live health probes are skipped."
    }
    foreach ($modelDirectory in @("diffusion_models", "vae", "loras", "text_encoders")) {
        if ($entry.source -notmatch [regex]::Escape("models\$modelDirectory")) {
            throw "$($entry.name) build does not create the model classification directory: $modelDirectory"
        }
    }
    if ($entry.source -match 'MODELS-NOT-INCLUDED|Set-Content[^\r\n]*data\\models|Copy-Item[^\r\n]*data\\models') {
        throw "$($entry.name) build must leave all four model classification directories empty."
    }
    if ($entry.source -notmatch [regex]::Escape('Copy-Item -Path (Join-Path $PythonRuntime "*") -Destination') -or
        $entry.source -notmatch [regex]::Escape('-Recurse -Force')) {
        throw "$($entry.name) build must copy the complete bundled Python runtime recursively."
    }
    foreach ($legacyDirectory in @("checkpoints", "unet", "text_encoder", "lora")) {
        $legacyPattern = [regex]::Escape("data\models\$legacyDirectory") + '(?:\\|["''])'
        if ($entry.source -match $legacyPattern) {
            throw "$($entry.name) build creates a retired model classification directory: $legacyDirectory"
        }
    }
}
$expectedCustomerDocuments = @(
    "USER-GUIDE.md",
    "MODELS.md",
    "DATA-STORAGE.md",
    "LICENSES.md",
    "PROMPT-ASSISTANT-ZH-CN.md",
    (New-UnicodeString @(0x4FBF, 0x643A, 0x7248, 0x64CD, 0x4F5C, 0x624B, 0x518C, 0x002E, 0x006D, 0x0064)),
    (New-UnicodeString @(0x6A21, 0x578B, 0x76EE, 0x5F55, 0x4E0E, 0x624B, 0x52A8, 0x5BFC, 0x5165, 0x002E, 0x006D, 0x0064)),
    (New-UnicodeString @(0x4FBF, 0x643A, 0x7248, 0x76EE, 0x5F55, 0x8BF4, 0x660E, 0x002E, 0x006D, 0x0064))
)
$portableRootDocument = New-UnicodeString @(0x4F7F, 0x7528, 0x8BF4, 0x660E, 0x002D, 0x5148, 0x770B, 0x8FD9, 0x91CC, 0x002E, 0x006D, 0x0064)
if ((@($ReleaseCustomerDocuments) -join '|') -ne ($expectedCustomerDocuments -join '|')) {
    throw "Release customer-document allowlist does not match the supported customer guides."
}
if ($ReleasePortableRootDocument -ne $portableRootDocument) {
    throw "Release portable root guide name does not match the supported quick-start guide."
}
foreach ($excludedDocument in @("STAGE-1-BASELINE.md", "PROJECT-BOOK.md")) {
    if ($packagingContractSource -match [regex]::Escape('"' + $excludedDocument + '"')) {
        throw "Internal development document entered the release customer-document allowlist: $excludedDocument"
    }
}
if ($installerSource -match [regex]::Escape('Copy-SourceTree (Join-Path $RepoRoot "docs")')) {
    throw "Installer must not copy the complete internal docs directory."
}
if ($portableSource -notmatch '(?m)^\s*externalModelRoots\s*=\s*@\(\)\s*$' -or
    $portableSource -notmatch '(?m)^\s*modelMirrors\s*=\s*@\(\)\s*$') {
    throw "Portable release config must not persist build-machine model roots or mirrors."
}

$documentProbe = Join-Path ([IO.Path]::GetTempPath()) ("h3-document-contract-" + [Guid]::NewGuid().ToString("N"))
$documentSource = Join-Path $documentProbe "source"
$documentStage = Join-Path $documentProbe "stage"
try {
    New-Item -ItemType Directory -Force -Path (Join-Path $documentSource "docs") | Out-Null
    foreach ($document in $expectedCustomerDocuments) {
        $documentFixturePath = Join-Path $documentSource (Join-Path "docs" $ReleaseCustomerDocumentMap[$document])
        New-Item -ItemType Directory -Force -Path (Split-Path -Parent $documentFixturePath) | Out-Null
        Set-Content -LiteralPath $documentFixturePath -Value "portable customer documentation" -Encoding UTF8
    }
    Set-Content -LiteralPath (Join-Path $documentSource (Join-Path "docs" $ReleaseCustomerDocumentMap["USER-GUIDE.md"])) -Value "portable quick start" -Encoding UTF8
    Set-Content -LiteralPath (Join-Path $documentSource "docs\STAGE-1-BASELINE.md") -Value 'C:\build-machine-models' -Encoding UTF8
    Set-Content -LiteralPath (Join-Path $documentSource "docs\PROJECT-BOOK.md") -Value 'C:\build-machine\workspace' -Encoding UTF8
    Copy-ReleaseCustomerDocuments -RepoRoot $documentSource -PackageRoot $documentStage
    $copiedDocuments = @(Get-ChildItem -LiteralPath (Join-Path $documentStage "docs") -File | ForEach-Object { $_.Name } | Sort-Object)
    if (($copiedDocuments -join '|') -ne (($expectedCustomerDocuments | Sort-Object) -join '|')) {
        throw "Release document fixture did not copy the exact customer-document allowlist."
    }
    if (-not (Test-Path -LiteralPath (Join-Path $documentStage $portableRootDocument) -PathType Leaf)) {
        throw "Release document fixture did not copy the portable root quick-start guide."
    }
    foreach ($developerPath in @(
        'C:\build-machine\workspace',
        'C:\build-machine-models',
        'D:\external-models\comfyui'
    )) {
        Set-Content -LiteralPath (Join-Path $documentSource (Join-Path "docs" $ReleaseCustomerDocumentMap["USER-GUIDE.md"])) -Value $developerPath -Encoding UTF8
        $pathLeakRejected = $false
        try {
            Copy-ReleaseCustomerDocuments `
                -RepoRoot $documentSource `
                -PackageRoot (Join-Path $documentProbe ("rejected-stage-" + [Guid]::NewGuid().ToString("N")))
        } catch {
            $pathLeakRejected = $true
        }
        if (-not $pathLeakRejected) {
            throw "Release document fixture accepted a developer-machine absolute path: $developerPath"
        }
    }
} finally {
    if (Test-Path -LiteralPath $documentProbe) {
        Remove-Item -LiteralPath $documentProbe -Recurse -Force
    }
}
$ownershipProbe = Join-Path ([IO.Path]::GetTempPath()) ("h3-packaging-contract-" + [Guid]::NewGuid().ToString("N"))
$ownershipMarker = Get-PackagingOwnerMarkerPath $ownershipProbe
try {
    Initialize-PackagingOwnedDirectory -Directory $ownershipProbe -Kind "configuration-probe" -RepoRoot $RepoRoot | Out-Null
    Set-Content -LiteralPath (Join-Path $ownershipProbe "sentinel.txt") -Value "owned" -Encoding Ascii
    $wrongKindRejected = $false
    try {
        Initialize-PackagingOwnedDirectory -Directory $ownershipProbe -Kind "wrong-kind" -RepoRoot $RepoRoot -Force | Out-Null
    } catch {
        $wrongKindRejected = $true
    }
    if (-not $wrongKindRejected -or -not (Test-Path -LiteralPath (Join-Path $ownershipProbe "sentinel.txt") -PathType Leaf)) {
        throw "Packaging ownership marker did not prevent a mismatched forced replacement."
    }
} finally {
    if (Test-Path -LiteralPath $ownershipMarker -PathType Leaf) {
        Remove-PackagingOwnedDirectory -Directory $ownershipProbe -Kind "configuration-probe" -RepoRoot $RepoRoot
    }
}
if ((Test-Path -LiteralPath $ownershipProbe) -or (Test-Path -LiteralPath $ownershipMarker)) {
    throw "Packaging ownership helper did not remove its isolated probe directory and marker."
}
$overlapRejected = $false
try {
    Assert-PackagingPathsDoNotOverlap -First (Join-Path $RepoRoot "packaging-probe") -Second (Join-Path $RepoRoot "packaging-probe\nested")
} catch {
    $overlapRejected = $true
}
if (-not $overlapRejected) { throw "Packaging path overlap contract accepted nested work directories." }
$protectedParentRejected = $false
$protectedProbeParent = Join-Path ([IO.Path]::GetTempPath()) ("h3-protected-parent-" + [Guid]::NewGuid().ToString("N"))
try {
    Assert-SafePackagingDirectory -Directory $protectedProbeParent -ProtectedPaths (Join-Path $protectedProbeParent "protected\child") | Out-Null
} catch {
    $protectedParentRejected = $true
}
if (-not $protectedParentRejected) { throw "Packaging safety contract accepted an ancestor of a protected path." }

$outputProbe = Join-Path ([IO.Path]::GetTempPath()) ("h3-output-contract-" + [Guid]::NewGuid().ToString("N"))
$outputMarker = Get-PackagingOwnerMarkerPath $outputProbe
try {
    Initialize-PackagingOwnedDirectory -Directory $outputProbe -Kind "output-probe" -RepoRoot $RepoRoot | Out-Null
    $outputArtifacts = @(
        (Join-Path $outputProbe "candidate.zip"),
        (Join-Path $outputProbe "candidate.zip.sha256"),
        (Join-Path $outputProbe "candidate.PACKAGE-MANIFEST.json"),
        (Join-Path $outputProbe "candidate.SBOM.cdx.json")
    )
    foreach ($artifact in $outputArtifacts) { Set-Content -LiteralPath $artifact -Value "old" -Encoding Ascii }
    $unrelatedOutput = Join-Path $outputProbe "unrelated.txt"
    Set-Content -LiteralPath $unrelatedOutput -Value "keep" -Encoding Ascii
    $existingOutputRejected = $false
    try {
        Assert-PackagingOutputSetAvailable -OutputDirectory $outputProbe -ArtifactPaths $outputArtifacts
    } catch {
        $existingOutputRejected = $true
    }
    if (-not $existingOutputRejected) { throw "Packaging output preflight accepted an existing output set without -Force." }
    Remove-PackagingOutputSet -OutputDirectory $outputProbe -ArtifactPaths $outputArtifacts -Force
    if (@($outputArtifacts | Where-Object { Test-Path -LiteralPath $_ }).Count -ne 0 -or
        -not (Test-Path -LiteralPath $unrelatedOutput -PathType Leaf)) {
        throw "Packaging output replacement removed the wrong files."
    }
    New-Item -ItemType Directory -Path $outputArtifacts[0] | Out-Null
    $directoryOutputRejected = $false
    try {
        Assert-PackagingOutputSetAvailable -OutputDirectory $outputProbe -ArtifactPaths $outputArtifacts -Force
    } catch {
        $directoryOutputRejected = $true
    }
    if (-not $directoryOutputRejected) {
        throw "Packaging output preflight accepted a directory at an artifact path."
    }
} finally {
    if (Test-Path -LiteralPath $outputMarker -PathType Leaf) {
        Remove-PackagingOwnedDirectory -Directory $outputProbe -Kind "output-probe" -RepoRoot $RepoRoot
    }
}
if ((Test-Path -LiteralPath $outputProbe) -or (Test-Path -LiteralPath $outputMarker)) {
    throw "Packaging output helper did not remove its isolated probe directory and marker."
}

$runtimeBuilderSource = Get-Content -LiteralPath (Join-Path $ScriptRoot "Build-PythonRuntime.ps1") -Raw -Encoding UTF8
$runtimeContractSource = Get-Content -LiteralPath (Join-Path $ScriptRoot "Runtime-DependencyContract.ps1") -Raw -Encoding UTF8
foreach ($entry in @(
    [pscustomobject]@{
        name = "portable"
        source = $portableSource
        requiredSkillTexts = @(
            'Join-Path $RepoRoot "skills\h3-personal-video-director"',
            'Join-Path $PackageRoot "skills\h3-personal-video-director"'
        )
    },
    [pscustomobject]@{
        name = "installer"
        source = $installerSource
        requiredSkillTexts = @(
            'Join-Path $RepoRoot "skills"',
            'Join-Path $StageDirectory "skills"'
        )
    }
)) {
    foreach ($required in @("Runtime-DependencyContract.ps1", "Test-CachedPythonRuntime", "Assert-CachedPythonRuntime", '"-Force"')) {
        if ($entry.source -notmatch [regex]::Escape($required)) {
            throw "$($entry.name) build does not invalidate stale Python runtime caches: $required"
        }
    }
    if ($entry.source -notmatch [regex]::Escape('Join-Path $ScriptRoot "model-package.manifest.json"')) {
        throw "$($entry.name) build does not embed the default all-mode model manifest."
    }
    foreach ($requiredSkillText in $entry.requiredSkillTexts) {
        if ($entry.source -notmatch [regex]::Escape($requiredSkillText)) {
            throw "$($entry.name) build does not include the custom prompt Skill source tree: $requiredSkillText"
        }
    }
}
foreach ($required in @(
    "Get-InnoSetupCompiler",
    "H3-Studio-Core-Setup-x64",
    "SkipInferenceDependencies",
    "KeepStage"
)) {
    if ($installerSource -notmatch [regex]::Escape($required)) {
        throw "Installer build is missing the single-toolchain/core contract: $required"
    }
}
if ($installerSource -match '(?i)tauri\s+build|tauri\.prod\.conf') {
    throw "Installer build must not invoke the retired Tauri/NSIS packaging path."
}
foreach ($required in @("H3-Studio-Core-Portable-x64", "runtimeProfile", "dependencySet")) {
    if ($portableSource -notmatch [regex]::Escape($required)) {
        throw "Portable build is missing the core runtime contract: $required"
    }
}
foreach ($required in @("requirementsSha256", "dependencyContractVersion", "RequiredComfyKitchenVersion")) {
    if ($runtimeBuilderSource -notmatch $required) { throw "Runtime manifest contract is missing: $required" }
}
if ($runtimeBuilderSource -notmatch [regex]::Escape("Remove-StagedPythonArtifacts -RuntimeRoot `$destinationPath")) {
    throw "Python runtime cache is not pruned before it is reused by release stages."
}
foreach ($required in @('direct_url.json', 'requirements-installed.txt', 'Parent.Name -like "*.dist-info"')) {
    if ($runtimeContractSource -notmatch [regex]::Escape($required)) {
        throw "Runtime pruning contract does not remove local build provenance: $required"
    }
}
foreach ($unneededRuntimePath in @(
    "Lib/site-packages/accelerate/test_utils",
    "Lib/site-packages/annotated_types/test_cases.py",
    "Lib/site-packages/numpy/conftest.py",
    "Lib/site-packages/numpy/distutils/checks/test_flags.c",
    "Lib/site-packages/transformers/testing_utils.py",
    "tcl/tix8.4.3/demos"
)) {
    if ($runtimeContractSource -notmatch [regex]::Escape($unneededRuntimePath)) {
        throw "Runtime pruning does not remove a development-only dependency path: $unneededRuntimePath"
    }
}
foreach ($required in @('preservedRuntimeScripts = @("ninja.exe")', 'isUnneededRuntimeScript')) {
    if ($runtimeContractSource -notmatch [regex]::Escape($required)) {
        throw "Runtime pruning does not remove host-bound Python console launchers: $required"
    }
}
foreach ($required in @(
    'Lib\site-packages\numpy\testing\_private\utils.py',
    'from numpy._core.tests._natype import pd_NA',
    'pd_NA = object()'
)) {
    if ($runtimeContractSource -notmatch [regex]::Escape($required)) {
        throw "Runtime pruning does not replace NumPy's private test sentinel dependency: $required"
    }
}
foreach ($required in @(
    'RequiredComfyKitchenVersion = "0.2.28"',
    'RequiredSageAttentionVersion = "2.2.0+cu130torch2.10.0andhigher.post6"',
    'RuntimeDependencyContractVersion = "2026-08-12.2"',
    'ForbiddenRuntimeDistributions = @("gradio", "gradio-client", "comfy", "comfyui")',
    "Get-PinnedRequirementMap",
    "Get-ExpectedRuntimeDistributionMap",
    "metadata.version('comfy-kitchen')",
    "metadata.version('sageattention')"
)) {
    if ($runtimeContractSource -notmatch [regex]::Escape($required)) { throw "Runtime cache probe is missing: $required" }
}
$launcherSource = Get-Content -LiteralPath (Join-Path $ScriptRoot "Start-H3-Studio.ps1") -Raw -Encoding UTF8
foreach ($required in @("H3_STORAGE_MODE", "H3_STUDIO_RELEASE_STRICT", "H3_STUDIO_FFMPEG_DIR", "H3_STUDIO_PORTABLE_LAUNCHED", "H3_STUDIO_LAUNCHER_PID", "H3_STUDIO_LAUNCHER_STARTED_FILETIME", "Threading.Mutex", "ffprobe.exe")) {
    if ($launcherSource -notmatch $required) { throw "Portable launcher is missing: $required" }
}
if ($launcherSource -notmatch [regex]::Escape('Join-Path (Split-Path -Parent $python) "Scripts"')) {
    throw "Portable launcher does not expose the preserved Ninja runtime tool."
}

$zipProbe = Join-Path ([IO.Path]::GetTempPath()) ("h3-zip-contract-" + [Guid]::NewGuid().ToString("N"))
$zipProbeSource = Join-Path $zipProbe "arbitrary-stage-name"
$zipProbeArchive = Join-Path $zipProbe "probe.zip"
try {
    New-Item -ItemType Directory -Force -Path (Join-Path $zipProbeSource "empty"), (Join-Path $zipProbeSource "nested") | Out-Null
    Set-Content -LiteralPath (Join-Path $zipProbeSource "nested\payload.txt") -Value "payload" -Encoding Ascii
    New-ReleaseZipArchive -SourceDirectory $zipProbeSource -DestinationPath $zipProbeArchive -RootDirectoryName "H3 minmax"
    Add-Type -AssemblyName System.IO.Compression.FileSystem
    $zip = [IO.Compression.ZipFile]::OpenRead($zipProbeArchive)
    try {
        $entryNames = @($zip.Entries | ForEach-Object { $_.FullName.Replace('\', '/') })
        if (@($entryNames | Where-Object { -not $_.StartsWith("H3 minmax/", [StringComparison]::Ordinal) }).Count -or
            "H3 minmax/empty/" -notin $entryNames -or
            "H3 minmax/nested/payload.txt" -notin $entryNames) {
            throw "Release ZIP helper did not enforce the H3 minmax root and empty-directory layout."
        }
    } finally {
        $zip.Dispose()
    }
} finally {
    if (Test-Path -LiteralPath $zipProbe) { Remove-Item -LiteralPath $zipProbe -Recurse -Force }
}

$catalog = Get-Content -LiteralPath (Join-Path $RepoRoot "config\models.json") -Raw -Encoding UTF8 | ConvertFrom-Json
function Get-ManifestProperty([object]$Object, [string]$Name) {
    if ($null -eq $Object) { return $null }
    $property = $Object.PSObject.Properties[$Name]
    if ($null -eq $property) { return $null }
    return $property.Value
}

function Get-AlternateArtifactKeys([object]$Object) {
    return @(
        @(Get-ManifestProperty $Object "alternate_artifacts") |
            Where-Object { $null -ne $_ } |
            ForEach-Object { "{0}:{1}" -f [Int64]$_.size, ([string]$_.sha256).ToLowerInvariant() } |
            Sort-Object
    )
}

function Get-AliasKeys([object]$Object) {
    return @(
        @(Get-ManifestProperty $Object "aliases") |
            Where-Object { $null -ne $_ } |
            ForEach-Object { ([string]$_).ToLowerInvariant() } |
            Sort-Object
    )
}

$catalogArtifacts = @($catalog.models) + @($catalog.auxiliary) + @($catalog.accelerators)
$catalogById = @{}
foreach ($artifact in $catalogArtifacts) { $catalogById[[string]$artifact.id] = $artifact }
$modelPackagePaths = @(
    Join-Path $ScriptRoot "model-package.manifest.json"
    Join-Path $ScriptRoot "model-package.ref2va-parity.manifest.json"
)
foreach ($modelPackagePath in $modelPackagePaths) {
    if (-not (Test-Path -LiteralPath $modelPackagePath -PathType Leaf)) {
        throw "Model package manifest is missing: $modelPackagePath"
    }
    $modelPackage = Get-Content -LiteralPath $modelPackagePath -Raw -Encoding UTF8 | ConvertFrom-Json
    $catalogPackId = [string](Get-ManifestProperty $modelPackage "catalogPackId")
    $catalogPack = @($catalog.packs | Where-Object { [string]$_.id -eq $catalogPackId }) | Select-Object -First 1
    if (-not $catalogPack) { throw "Unknown model catalog pack: $catalogPackId" }
    $packageFiles = @($modelPackage.models) + @($modelPackage.auxiliary) + @($modelPackage.turbo_loras)
    $packIds = @($catalogPack.files | ForEach-Object { [string]$_ })
    if ($packIds.Count -ne $packageFiles.Count) { throw "Model package catalog count is stale: $catalogPackId" }
    foreach ($artifactId in $packIds) {
        $item = $catalogById[$artifactId]
        $matches = @($packageFiles | Where-Object { [string]$_.id -eq $artifactId })
        if (-not $item -or $matches.Count -ne 1) { throw "Model package catalog mismatch: $artifactId" }
        $match = $matches[0]
        if ([string]$match.path -ne [string]$item.canonical_path -or
            [Int64]$match.bytes -ne [Int64]$item.size -or
            [string]$match.sha256 -ne [string]$item.sha256 -or
            [string](Get-ManifestProperty $match "repository_commit") -ne [string](Get-ManifestProperty $item "source_revision") -or
            ((Get-AliasKeys $match) -join '|') -ne ((Get-AliasKeys $item) -join '|') -or
            ((Get-AlternateArtifactKeys $match) -join '|') -ne ((Get-AlternateArtifactKeys $item) -join '|')) {
            throw "Model package catalog mismatch: $artifactId"
        }
    }
    $readmeName = [string](Get-ManifestProperty $modelPackage "readme")
    if ([string]::IsNullOrWhiteSpace($readmeName) -or
        -not (Test-Path -LiteralPath (Join-Path $ScriptRoot $readmeName) -PathType Leaf)) {
        throw "Model package README is missing: $catalogPackId"
    }

    $packageTurbo = @($modelPackage.turbo_loras)
    if ($packageTurbo | Where-Object {
        [string]$_.id -eq 'ckpt850_t8' -or [string]$_.path -match 'T8_comfyui|non.?ema'
    }) { throw "Non-EMA T8 LoRA must not be distributed." }
    $requiredLightx2vVariant = if ($catalogPackId -eq "h3-ref2va-full-parity") {
        "lightx2v_ref_rank20"
    } else {
        "lightx2v_rank21"
    }
    $lightx2v = @($packageTurbo | Where-Object {
        [string](Get-ManifestProperty $_ "variant") -eq $requiredLightx2vVariant
    }) | Select-Object -First 1
    if (-not $lightx2v -or [double](Get-ManifestProperty $lightx2v "recommended_strength") -ne 0.75) {
        throw "Model package is missing the pinned $requiredLightx2vVariant LoRA."
    }
    if ($catalogPackId -eq "h3-pruned" -and $packageTurbo.Count -ne 3) {
        throw "Legacy pruned model package must contain three verified Turbo LoRAs."
    }
    if ($catalogPackId -eq "h3-all-modes" -and $packageTurbo.Count -ne 4) {
        throw "All-mode model package must contain all four verified Turbo LoRAs."
    }
    if ($catalogPackId -eq "h3-ref2va-full-parity" -and
        ($packageTurbo.Count -ne 1 -or [string]$packageTurbo[0].id -ne "turbo_lightx2v_ref_rank20")) {
        throw "Ref2VA parity package must contain only the pinned Ref2V rank-20 LightX2V LoRA."
    }
}
if ([string]$catalog.default_pack_id -ne "h3-all-modes") {
    throw "Studio default model pack must be h3-all-modes."
}
$releaseLayoutSource = Get-Content -LiteralPath (Join-Path $ScriptRoot "Test-ReleaseLayout.ps1") -Raw -Encoding UTF8
foreach ($required in @(
    'huggingFace =',
    'githubFineGrained =',
    'awsAccessKey =',
    'jwt =',
    'bearerToken =',
    'privateKey =',
    '$relative -match ''^data/''',
    'outputs/README.txt',
    'Release contains credential-like literal values'
)) {
    if ($releaseLayoutSource -notmatch [regex]::Escape($required)) {
        throw "Release layout does not enforce credential-literal scanning: $required"
    }
}
foreach ($required in @(
    'foreach ($launcherName in @("Start-H3-Studio.ps1", "Start-H3-Studio.cmd"))',
    'Get-FileHash -LiteralPath $sourceLauncher -Algorithm SHA256',
    'Portable launcher does not match packaging source'
)) {
    if ($releaseLayoutSource -notmatch [regex]::Escape($required)) {
        throw "Release layout does not pin packaged launchers to packaging source: $required"
    }
}
foreach ($required in @(
    "H3-Studio.exe",
    "config\release-content.manifest.json",
    "diffusion_models",
    "vae",
    "loras",
    "text_encoders",
    "Assert-ReleaseContentPolicy",
    "model classification directories must be empty"
)) {
    if ($releaseLayoutSource -notmatch [regex]::Escape($required)) {
        throw "Release layout contract is missing: $required"
    }
}
foreach ($required in @(
    '"docs\USER-GUIDE.md"',
    '"docs\MODELS.md"',
    '$required += @($ReleaseCustomerDocuments | ForEach-Object { "docs\$_" })',
    '$required += $ReleasePortableRootDocument',
    "Assert-ReleasePackageTextProvenance"
)) {
    if ($releaseLayoutSource -notmatch [regex]::Escape($required)) {
        throw "Release layout contract does not validate customer documents or text provenance: $required"
    }
}
foreach ($required in @('if ($Distribution -eq "installed")', 'unins000.dat', 'unins000.exe')) {
    if ($releaseLayoutSource -notmatch [regex]::Escape($required)) {
        throw "Installed release layout does not narrowly allow Inno Setup uninstaller files: $required"
    }
}
$runtimeHealthSource = Get-Content -LiteralPath (Join-Path $ScriptRoot "runtime_health.py") -Raw -Encoding UTF8
foreach ($required in @(
    'RELEASE_CONTENT_MANIFEST = "config/release-content.manifest.json"',
    'REQUIRED_MODEL_DIRECTORIES = ("diffusion_models", "vae", "loras", "text_encoders")',
    "load_release_content_contract",
    "validate_runtime_assets",
    "inspect_model_directories",
    '"model classification directories must be empty: "',
    'failures.append("release content manifest is missing")',
    "inference_pipeline_import_status",
    "AutoModelForCausalLM",
    "np.asarray([1.0, 2.0], dtype=np.float32)"
)) {
    if ($runtimeHealthSource -notmatch [regex]::Escape($required)) {
        throw "Runtime health check is missing the release content contract: $required"
    }
}
if ($runtimeHealthSource -match [regex]::Escape('"sha256": "30eb3c2cc7fb6b470d9717ff840d359313ac27cd64b705e32da1baa10f72d6a8"') -or
    $runtimeHealthSource -match [regex]::Escape('"bytes": 5510600')) {
    throw "Runtime health check must read fixed runtime asset records from release-content.manifest.json."
}
foreach ($required in @(
    "h3-all-modes",
    "ref2va_full_int8",
    "fl2va_pruned_int8",
    "turbo_lightx2v_rank21",
    "turbo_lightx2v_ref_rank20",
    "turbo_ema_ckpt850",
    "turbo_ckpt500"
)) {
    if ($releaseLayoutSource -notmatch [regex]::Escape($required)) {
        throw "Release layout contract does not enforce the default all-mode manifest: $required"
    }
}

foreach ($resource in @("EULA.txt", "APPLICABLE-REGION-NOTICE.txt", "FIRST-RUN-CHECKLIST.json", "THIRD-PARTY-NOTICES.txt")) {
    if (-not (Test-Path -LiteralPath (Join-Path $ScriptRoot $resource) -PathType Leaf)) { throw "Release resource is missing: $resource" }
}

$portableLauncherTest = Join-Path $ScriptRoot "Test-PortableLauncher.ps1"
if (-not (Test-Path -LiteralPath $portableLauncherTest -PathType Leaf)) {
    throw "Portable launcher behavior test is missing: $portableLauncherTest"
}
& $portableLauncherTest -LauncherPath (Join-Path $ScriptRoot "Start-H3-Studio.ps1")

$scripts = Get-ChildItem -LiteralPath $ScriptRoot -File -Filter "*.ps1"
$scripts += Get-Item -LiteralPath (Join-Path $RepoRoot "scripts\generate-code-inventory.ps1")
foreach ($script in $scripts) {
    $tokens = $null
    $errors = $null
    [System.Management.Automation.Language.Parser]::ParseFile($script.FullName, [ref]$tokens, [ref]$errors) | Out-Null
    if ($errors.Count) { throw "PowerShell parser failed for $($script.Name): $($errors[0].Message)" }
}

Write-Host "Packaging configuration passed for $expectedVersion."
