[CmdletBinding()]
param(
    [string]$RepoRoot,
    [string]$OutputDirectory,
    [string]$StageDirectory,
    [string]$DesktopExe,
    [string]$PythonRuntime,
    [string]$FfmpegDirectory,
    [string]$FfmpegLicensePath,
    [string]$MiniMaxLicensePath,
    [string]$SageAttentionWheel,
    [switch]$SkipDesktopBuild,
    [switch]$SkipInferenceDependencies,
    [switch]$SkipHealthCheck,
    [switch]$KeepStage,
    [switch]$Force
)

Set-StrictMode -Version Latest
$ErrorActionPreference = "Stop"

$RuntimeProfile = if ($SkipInferenceDependencies) { "core" } else { "inference" }
$DependencySet = if ($SkipInferenceDependencies) { "Base" } else { "Inference" }
$PackageName = if ($SkipInferenceDependencies) { "H3-Studio-Core-Portable-x64" } else { "H3-Studio-Portable-x64" }
$PortableRootDirectoryName = "H3 minmax"
$PackageVersion = "0.5.0-beta.1"
$PythonVersion = "3.11.14"
$MiniMaxLicenseUrl = "https://huggingface.co/MiniMaxAI/MiniMax-H3/resolve/main/LICENSE"
$MiniMaxLicenseSha256 = "59b99642b95ea21630e311198ddbfffbfe05aadba0c2f5d884cbdf4efcc90f44"
$ScriptRoot = Split-Path -Parent $MyInvocation.MyCommand.Path
$DefaultModelPackageManifest = Join-Path $ScriptRoot "model-package.manifest.json"
$ReleaseContentManifest = Join-Path $ScriptRoot "release-content.manifest.json"
. (Join-Path $ScriptRoot "Runtime-DependencyContract.ps1")
. (Join-Path $ScriptRoot "Release-PackagingContract.ps1")
if (-not $RepoRoot) { $RepoRoot = Split-Path -Parent $ScriptRoot }
$RepoRoot = [IO.Path]::GetFullPath($RepoRoot)
if (-not $OutputDirectory) { $OutputDirectory = Join-Path $RepoRoot "dist" }
if (-not $StageDirectory) { $StageDirectory = Join-Path $ScriptRoot ".stage\$PackageName" }
$OutputDirectory = [IO.Path]::GetFullPath($OutputDirectory)
$StageDirectory = [IO.Path]::GetFullPath($StageDirectory)
$OutputDirectory = Assert-SafePackagingDirectory -Directory $OutputDirectory -ProtectedPaths @($RepoRoot, $ScriptRoot)
$StageDirectory = Assert-SafePackagingDirectory -Directory $StageDirectory -ProtectedPaths @($RepoRoot, $ScriptRoot, $OutputDirectory)
Assert-PackagingPathsDoNotOverlap -First $StageDirectory -Second $OutputDirectory -Description "Portable stage and output directories"
$zipPath = Join-Path $OutputDirectory "$PackageName.zip"
$outputArtifacts = @(
    $zipPath,
    "$zipPath.sha256",
    (Join-Path $OutputDirectory "$PackageName.PACKAGE-MANIFEST.json"),
    (Join-Path $OutputDirectory "$PackageName.SBOM.cdx.json")
)
Assert-PackagingOutputSetAvailable -OutputDirectory $OutputDirectory -ArtifactPaths $outputArtifacts -Force:$Force
$ReleaseContentContract = Get-ReleaseContentContract -ManifestPath $ReleaseContentManifest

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

function Invoke-ReleaseCargoBuild {
    param(
        [Parameter(Mandatory = $true)][string]$Cargo,
        [Parameter(Mandatory = $true)][string]$ManifestPath
    )

    $remapRoots = [Collections.Generic.List[string]]::new()
    foreach ($candidate in @(
        $RepoRoot,
        [Environment]::GetFolderPath([Environment+SpecialFolder]::UserProfile),
        $env:CARGO_HOME,
        $env:RUSTUP_HOME
    )) {
        if (-not $candidate) { continue }
        $normalized = [IO.Path]::GetFullPath($candidate).TrimEnd('\', '/')
        if (-not $remapRoots.Contains($normalized)) { $remapRoots.Add($normalized) }
    }
    $flags = [Collections.Generic.List[string]]::new()
    for ($index = 0; $index -lt $remapRoots.Count; $index++) {
        $flags.Add("--remap-path-prefix")
        $flags.Add("$($remapRoots[$index])=H3_BUILD_ROOT_$index")
    }
    $flags.Add("--remap-path-scope")
    $flags.Add("all")
    $flags.Add("-C")
    $flags.Add("strip=symbols")
    $flags.Add("-C")
    $flags.Add("debuginfo=0")

    $previousEncoded = $env:CARGO_ENCODED_RUSTFLAGS
    $previousRustFlags = $env:RUSTFLAGS
    try {
        $env:CARGO_ENCODED_RUSTFLAGS = $flags -join [char]0x1f
        Remove-Item Env:RUSTFLAGS -ErrorAction SilentlyContinue
        Invoke-Native $Cargo build --manifest-path $ManifestPath --release
    } finally {
        if ($null -eq $previousEncoded) { Remove-Item Env:CARGO_ENCODED_RUSTFLAGS -ErrorAction SilentlyContinue }
        else { $env:CARGO_ENCODED_RUSTFLAGS = $previousEncoded }
        if ($null -eq $previousRustFlags) { Remove-Item Env:RUSTFLAGS -ErrorAction SilentlyContinue }
        else { $env:RUSTFLAGS = $previousRustFlags }
    }
}

function Get-RelativePathCompat {
    param(
        [Parameter(Mandatory = $true)][string]$BasePath,
        [Parameter(Mandatory = $true)][string]$ChildPath
    )
    $base = [IO.Path]::GetFullPath($BasePath).TrimEnd('\', '/') + [IO.Path]::DirectorySeparatorChar
    $child = [IO.Path]::GetFullPath($ChildPath)
    $baseUri = [Uri]::new($base)
    $childUri = [Uri]::new($child)
    return [Uri]::UnescapeDataString($baseUri.MakeRelativeUri($childUri).ToString()).Replace('/', [IO.Path]::DirectorySeparatorChar)
}

function Copy-ProductionFiles {
    param(
        [Parameter(Mandatory = $true)][string]$Source,
        [Parameter(Mandatory = $true)][string]$Destination,
        [Parameter(Mandatory = $true)][string[]]$IncludePatterns
    )
    New-Item -ItemType Directory -Force -Path $Destination | Out-Null
    foreach ($file in Get-ChildItem -LiteralPath $Source -Recurse -File -Force -ErrorAction SilentlyContinue) {
        $relative = Get-RelativePathCompat -BasePath $Source -ChildPath $file.FullName
        $normalized = $relative.Replace('\', '/')
        if (-not @($IncludePatterns | Where-Object { $normalized -like $_ }).Count) { continue }
        $packageRelative = Get-RelativePathCompat -BasePath $RepoRoot -ChildPath $file.FullName
        if (Test-IsReleaseWeightCandidate -Contract $ReleaseContentContract -RelativePath $packageRelative -File $file) {
            if (Get-AllowedRuntimeAssetRecord -Contract $ReleaseContentContract -RelativePath $packageRelative) {
                continue
            }
            throw "Repository source tree contains an unapproved model/weight artifact: $($file.FullName)"
        }
        $target = Join-Path $Destination $relative
        New-Item -ItemType Directory -Force -Path (Split-Path -Parent $target) | Out-Null
        Copy-Item -LiteralPath $file.FullName -Destination $target -Force
    }
}

function Copy-ProductionSourceLayout {
    param(
        [Parameter(Mandatory = $true)][string]$RepoRoot,
        [Parameter(Mandatory = $true)][string]$PackageRoot
    )

    Copy-ProductionFiles `
        -Source (Join-Path $RepoRoot "backend\h3studio_backend") `
        -Destination (Join-Path $PackageRoot "backend\h3studio_backend") `
        -IncludePatterns @("*.py", "*/*.py")
    Copy-ProductionFiles `
        -Source (Join-Path $RepoRoot "engine\h3_engine") `
        -Destination (Join-Path $PackageRoot "engine\h3_engine") `
        -IncludePatterns @(
            "*.py", "*/*.py", "third_party/*.txt",
            "vendor_wangp_h3/.h3-studio-wangp-commit",
            "vendor_wangp_h3/VENDOR_MANIFEST.json",
            "vendor_wangp_h3/LICENSE.wangp.txt"
        )
    Copy-ProductionFiles `
        -Source (Join-Path $RepoRoot "config") `
        -Destination (Join-Path $PackageRoot "config") `
        -IncludePatterns @(
            "models.json",
            "prompts/official/minimax-h3/SKILL.md",
            "prompts/official/minimax-h3/SOURCE.md",
            "prompts/official/minimax-h3/style-skills.json",
            "prompts/official/minimax-h3/references/*.txt",
            "prompts/custom/catalog.json"
        )
    Copy-ProductionFiles `
        -Source (Join-Path $RepoRoot "skills\h3-personal-video-director") `
        -Destination (Join-Path $PackageRoot "skills\h3-personal-video-director") `
        -IncludePatterns @(
            "SKILL.md",
            "agents/openai.yaml",
            "assets/*.yaml",
            "references/*.md"
        )
}

function Assert-DirectEngine {
    param(
        [Parameter(Mandatory = $true)][string]$EngineRoot,
        [Parameter(Mandatory = $true)][string]$PythonExe,
        [switch]$SkipRuntimeProbe
    )
    $findings = [Collections.Generic.List[string]]::new()
    $requirements = Join-Path $EngineRoot "requirements-runtime.txt"
    foreach ($line in Get-Content -LiteralPath $requirements -Encoding UTF8) {
        $trimmed = $line.Trim()
        if ($trimmed -and -not $trimmed.StartsWith("#") -and $trimmed -match '^(gradio|gradio-client|comfy|comfyui)([=<>!~\[]|$)') {
            $findings.Add("${requirements}: $trimmed")
        }
    }
    if ($findings.Count -gt 0) {
        throw "Engine requirements contain forbidden UI/runtime packages:`n$($findings -join "`n")"
    }
    if (-not $SkipRuntimeProbe) {
        Invoke-Native $PythonExe (Join-Path $ScriptRoot "runtime_health.py") --engine-root $EngineRoot
    }
}

function Copy-Ffmpeg {
    param([string]$SourceDirectory, [string]$Destination, [string]$LicensePath)
    if (-not $SourceDirectory) {
        $command = Get-Command ffmpeg.exe -ErrorAction SilentlyContinue
        if (-not $command) { throw "FFmpeg was not found. Pass -FfmpegDirectory." }
        $SourceDirectory = Split-Path -Parent $command.Source
    }
    $SourceDirectory = [IO.Path]::GetFullPath($SourceDirectory)
    foreach ($name in @("ffmpeg.exe", "ffprobe.exe")) {
        if (-not (Test-Path -LiteralPath (Join-Path $SourceDirectory $name) -PathType Leaf)) {
            throw "$name is missing from $SourceDirectory"
        }
    }
    New-Item -ItemType Directory -Force -Path $Destination | Out-Null
    Copy-Item -LiteralPath (Join-Path $SourceDirectory "ffmpeg.exe"), (Join-Path $SourceDirectory "ffprobe.exe") -Destination $Destination -Force
    Get-ChildItem -LiteralPath $SourceDirectory -File -Filter "*.dll" | Copy-Item -Destination $Destination -Force
    $resolvedLicense = if ($LicensePath) {
        [IO.Path]::GetFullPath($LicensePath)
    } else {
        Find-LicenseFile -StartDirectory $SourceDirectory
    }
    if (-not $resolvedLicense -or -not (Test-Path -LiteralPath $resolvedLicense -PathType Leaf)) {
        throw "FFmpeg license was not found. Pass -FfmpegLicensePath when the binary directory has no license file."
    }
    return [pscustomobject]@{
        SourceDirectory = $SourceDirectory
        LicensePath = $resolvedLicense
    }
}

function Find-LicenseFile {
    param([string]$StartDirectory)
    $current = [IO.DirectoryInfo]::new($StartDirectory)
    for ($depth = 0; $depth -lt 3 -and $current; $depth++) {
        $candidate = Get-ChildItem -LiteralPath $current.FullName -File -ErrorAction SilentlyContinue |
            Where-Object { $_.Name -match '^(LICENSE|COPYING)(\..*)?$' } |
            Select-Object -First 1
        if ($candidate) { return $candidate.FullName }
        $current = $current.Parent
    }
    return $null
}

function Copy-PythonPackageLicenses {
    param([string]$RuntimeRoot, [string]$Destination)
    $sitePackages = Join-Path $RuntimeRoot "Lib\site-packages"
    if (-not (Test-Path -LiteralPath $sitePackages -PathType Container)) { return }
    foreach ($metadata in Get-ChildItem -LiteralPath $sitePackages -Directory -Filter "*.dist-info") {
        $licenseFiles = Get-ChildItem -LiteralPath $metadata.FullName -Recurse -File -ErrorAction SilentlyContinue |
            Where-Object { $_.Name -match '^(LICENSE|COPYING|NOTICE)(\..*)?$' }
        if (-not $licenseFiles) { continue }
        $packageName = $metadata.Name -replace '\.dist-info$', ''
        $packageDestination = Join-Path $Destination $packageName
        New-Item -ItemType Directory -Force -Path $packageDestination | Out-Null
        foreach ($license in $licenseFiles) {
            $relative = (Get-RelativePathCompat -BasePath $metadata.FullName -ChildPath $license.FullName) -replace '[\\/]', '__'
            Copy-Item -LiteralPath $license.FullName -Destination (Join-Path $packageDestination $relative) -Force
        }
    }
}

foreach ($path in @("app", "backend", "engine", "desktop", "config", "skills")) {
    if (-not (Test-Path -LiteralPath (Join-Path $RepoRoot $path) -PathType Container)) {
        throw "Repository directory is missing: $path"
    }
}
if (-not $DesktopExe) {
    $desktopTargetRoot = if ($env:CARGO_TARGET_DIR) {
        [IO.Path]::GetFullPath($env:CARGO_TARGET_DIR)
    } else {
        Join-Path $RepoRoot "desktop\target"
    }
    $DesktopExe = Join-Path $desktopTargetRoot "release\h3-studio.exe"
    if (-not $SkipDesktopBuild) {
        $pnpm = (Get-Command pnpm.cmd -ErrorAction SilentlyContinue).Source
        $cargo = (Get-Command cargo.exe -ErrorAction SilentlyContinue).Source
        if (-not $pnpm -or -not $cargo) {
            throw "pnpm and cargo are required to build the Tauri executable. Pass -DesktopExe to use an existing release build."
        }
        Invoke-Native $pnpm --dir (Join-Path $RepoRoot "app") build
        Invoke-ReleaseCargoBuild -Cargo $cargo -ManifestPath (Join-Path $RepoRoot "desktop\Cargo.toml")
    }
}
$DesktopExe = [IO.Path]::GetFullPath($DesktopExe)
if (-not (Test-Path -LiteralPath $DesktopExe -PathType Leaf)) {
    throw "Tauri release executable not found: $DesktopExe"
}
$desktopVersion = (Get-Item -LiteralPath $DesktopExe).VersionInfo.ProductVersion
if (-not $desktopVersion -or $desktopVersion -notmatch '^0\.5\.0([.+-]|$)') {
    throw "Tauri executable version mismatch. Expected 0.5.0-beta.1, found '$desktopVersion': $DesktopExe"
}
$desktopForbiddenRoots = @(
    $RepoRoot,
    [Environment]::GetFolderPath([Environment+SpecialFolder]::UserProfile),
    $env:CARGO_HOME,
    $env:RUSTUP_HOME
)
Assert-ReleaseDesktopBinaryProvenance -Path $DesktopExe -ForbiddenRoots $desktopForbiddenRoots

if (-not $PythonRuntime) {
    $dependencyName = $DependencySet.ToLowerInvariant()
    $PythonRuntime = Join-Path $ScriptRoot ".runtime\python-$PythonVersion-$dependencyName"
    if (-not (Test-CachedPythonRuntime `
        -RuntimeRoot $PythonRuntime `
        -ScriptRoot $ScriptRoot `
        -DependencySet $DependencySet `
        -SageAttentionWheel $SageAttentionWheel `
        -SkipRuntimeProbe:$SkipHealthCheck)) {
        Write-Host "Cached Python runtime is missing or stale; rebuilding $dependencyName dependencies."
        $runtimeArguments = @(
            "-Destination", $PythonRuntime,
            "-DependencySet", $DependencySet,
            "-Force"
        )
        if ($SageAttentionWheel) { $runtimeArguments += @("-SageAttentionWheel", $SageAttentionWheel) }
        & (Join-Path $ScriptRoot "Build-PythonRuntime.ps1") @runtimeArguments
        if ($LASTEXITCODE -ne 0) { throw "Portable Python runtime build failed." }
    }
}
$PythonRuntime = [IO.Path]::GetFullPath($PythonRuntime)
Assert-CachedPythonRuntime `
    -RuntimeRoot $PythonRuntime `
    -ScriptRoot $ScriptRoot `
    -DependencySet $DependencySet `
    -SageAttentionWheel $SageAttentionWheel `
    -SkipRuntimeProbe:$SkipHealthCheck
Assert-DirectEngine `
    -EngineRoot (Join-Path $RepoRoot "engine") `
    -PythonExe (Join-Path $PythonRuntime "python.exe") `
    -SkipRuntimeProbe:$SkipHealthCheck
$StageDirectory = Initialize-PackagingOwnedDirectory `
    -Directory $StageDirectory `
    -Kind "portable-stage" `
    -RepoRoot $RepoRoot `
    -ProtectedPaths @($RepoRoot, $ScriptRoot, $OutputDirectory) `
    -Force:$Force

Copy-Item -LiteralPath $DesktopExe -Destination (Join-Path $StageDirectory "H3-Studio.exe") -Force
Copy-ProductionSourceLayout -RepoRoot $RepoRoot -PackageRoot $StageDirectory
Copy-ReleaseCustomerDocuments -RepoRoot $RepoRoot -PackageRoot $StageDirectory
Copy-AllowedRuntimeAssets -RepoRoot $RepoRoot -PackageRoot $StageDirectory -ManifestPath $ReleaseContentManifest
$stagePythonRoot = Join-Path $StageDirectory "runtime\python"
New-Item -ItemType Directory -Force -Path $stagePythonRoot | Out-Null
Copy-Item -Path (Join-Path $PythonRuntime "*") -Destination $stagePythonRoot -Recurse -Force
Remove-StagedPythonArtifacts -RuntimeRoot $stagePythonRoot
$stagePth = Join-Path $stagePythonRoot "python311._pth"
if (-not (Test-Path -LiteralPath $stagePth -PathType Leaf)) {
    throw "Portable runtime is missing its isolation file: $stagePth"
}
$pthEntries = [Collections.Generic.List[string]]::new()
foreach ($entry in Get-Content -LiteralPath $stagePth -Encoding Ascii) {
    if ($entry.Trim()) { $pthEntries.Add($entry.Trim()) }
}
foreach ($sourceEntry in @("..\..\backend", "..\..\engine")) {
    if (-not $pthEntries.Contains($sourceEntry)) { $pthEntries.Add($sourceEntry) }
}
Set-Content -LiteralPath $stagePth -Value $pthEntries -Encoding Ascii

$ffmpegInput = Copy-Ffmpeg `
    -SourceDirectory $FfmpegDirectory `
    -Destination (Join-Path $StageDirectory "tools\ffmpeg") `
    -LicensePath $FfmpegLicensePath
Copy-Item -LiteralPath `
    (Join-Path $ScriptRoot "runtime_health.py"), `
    (Join-Path $ScriptRoot "Test-PortableRuntime.ps1") `
    -Destination (Join-Path $StageDirectory "tools") -Force
Copy-Item -LiteralPath (Join-Path $ScriptRoot "Start-H3-Studio.ps1"), (Join-Path $ScriptRoot "Start-H3-Studio.cmd") -Destination $StageDirectory -Force
Copy-Item -LiteralPath (Join-Path $ScriptRoot "PORTABLE-README.txt") -Destination (Join-Path $StageDirectory "README.txt") -Force
if ($SkipInferenceDependencies) {
    Add-Content -LiteralPath (Join-Path $StageDirectory "README.txt") -Encoding UTF8 -Value @"

Core runtime profile
--------------------
This archive intentionally contains only the base Python service runtime. The UI
can start and report model/runtime readiness, but local GPU generation remains
unavailable until a verified inference runtime is installed in runtime\python.
"@
}

$promptTemplatePath = Join-Path $RepoRoot "config\prompts\templates\full-reference-rewrite.txt"
if (-not (Test-Path -LiteralPath $promptTemplatePath -PathType Leaf)) {
    throw "Prompt template is missing: $promptTemplatePath"
}
Copy-Item -LiteralPath $promptTemplatePath -Destination (Join-Path $StageDirectory "prompt-template.md") -Force

New-Item -ItemType Directory -Force -Path `
    (Join-Path $StageDirectory "outputs\projects"), `
    (Join-Path $StageDirectory "data\models\diffusion_models"), `
    (Join-Path $StageDirectory "data\models\vae"), `
    (Join-Path $StageDirectory "data\models\loras"), `
    (Join-Path $StageDirectory "data\models\text_encoders") | Out-Null

$portableConfiguration = [ordered]@{
    schemaVersion = 2
    distribution = "portable"
    applicationVersion = $PackageVersion
    dataDirectory = "data"
    libraryDirectory = "outputs"
    promptTemplate = "prompt-template.md"
    externalModelRoots = @()
    modelMirrors = @()
    runtimeProfile = $RuntimeProfile
    runtime = [ordered]@{
        python = "runtime\python\python.exe"
        ffmpegDirectory = "tools\ffmpeg"
        dependencySet = $DependencySet.ToLowerInvariant()
        systemFallback = $false
    }
    modelsBundled = $false
    modelPackageManifest = "config\model-package.manifest.json"
}
$portableConfiguration | ConvertTo-Json -Depth 5 | Set-Content -LiteralPath (Join-Path $StageDirectory "config\portable.json") -Encoding UTF8
Copy-Item -LiteralPath (Join-Path $ScriptRoot "OUTPUTS-README.txt") -Destination (Join-Path $StageDirectory "outputs\README.txt") -Force

$licenseRoot = Join-Path $StageDirectory "licenses"
New-Item -ItemType Directory -Force -Path $licenseRoot | Out-Null
Copy-Item -LiteralPath (Join-Path $ScriptRoot "THIRD-PARTY-NOTICES.txt") -Destination $licenseRoot -Force
Copy-Item -LiteralPath (Join-Path $ScriptRoot "EULA.txt") -Destination (Join-Path $licenseRoot "EULA.txt") -Force
Copy-Item -LiteralPath (Join-Path $ScriptRoot "APPLICABLE-REGION-NOTICE.txt") -Destination (Join-Path $licenseRoot "APPLICABLE-REGION-NOTICE.txt") -Force
Copy-Item -LiteralPath (Join-Path $ScriptRoot "FIRST-RUN-CHECKLIST.json") -Destination (Join-Path $StageDirectory "config\FIRST-RUN-CHECKLIST.json") -Force
Copy-Item -LiteralPath $DefaultModelPackageManifest -Destination (Join-Path $StageDirectory "config\model-package.manifest.json") -Force
Copy-Item -LiteralPath $ReleaseContentManifest -Destination (Join-Path $StageDirectory "config\release-content.manifest.json") -Force

if (-not $MiniMaxLicensePath) {
    $MiniMaxLicensePath = Join-Path $ScriptRoot ".cache\MiniMax-H3-LICENSE.txt"
    if (-not (Test-Path -LiteralPath $MiniMaxLicensePath -PathType Leaf)) {
        New-Item -ItemType Directory -Force -Path (Split-Path -Parent $MiniMaxLicensePath) | Out-Null
        Invoke-WebRequest -UseBasicParsing -Uri $MiniMaxLicenseUrl -OutFile $MiniMaxLicensePath
    }
}
if (-not (Test-Path -LiteralPath $MiniMaxLicensePath -PathType Leaf)) {
    throw "MiniMax H3 license was not found: $MiniMaxLicensePath"
}
$actualLicenseHash = (Get-FileHash -LiteralPath $MiniMaxLicensePath -Algorithm SHA256).Hash.ToLowerInvariant()
if ($actualLicenseHash -ne $MiniMaxLicenseSha256) {
    throw "MiniMax H3 license hash mismatch. Expected $MiniMaxLicenseSha256, got $actualLicenseHash."
}
Copy-Item -LiteralPath $MiniMaxLicensePath -Destination (Join-Path $licenseRoot "MiniMax-H3-LICENSE.txt") -Force

$wanGpLicense = Join-Path $RepoRoot ".vendor-src\Wan2GP\LICENSE.txt"
if (-not (Test-Path -LiteralPath $wanGpLicense -PathType Leaf)) { throw "WanGP license was not found: $wanGpLicense" }
Copy-Item -LiteralPath $wanGpLicense -Destination (Join-Path $licenseRoot "WanGP-LICENSE.txt") -Force
$pythonLicense = Find-LicenseFile -StartDirectory $PythonRuntime
if (-not $pythonLicense) { throw "CPython license was not found in $PythonRuntime" }
Copy-Item -LiteralPath $pythonLicense -Destination (Join-Path $licenseRoot "CPython-LICENSE.txt") -Force
Copy-Item -LiteralPath $ffmpegInput.LicensePath -Destination (Join-Path $licenseRoot "FFmpeg-LICENSE.txt") -Force
Copy-PythonPackageLicenses -RuntimeRoot $PythonRuntime -Destination (Join-Path $licenseRoot "python-packages")

$forbiddenDirectories = Get-ChildItem -LiteralPath $StageDirectory -Recurse -Directory -Force |
    Where-Object { $_.Name -match '^(gradio|gradio_client|comfy|comfyui)(-|$)' }
if ($forbiddenDirectories) {
    throw "Forbidden ComfyUI/Gradio directories found in stage: $($forbiddenDirectories.FullName -join ', ')"
}
Assert-ReleaseContentPolicy -PackageRoot $StageDirectory -ManifestPath $ReleaseContentManifest

& (Join-Path $ScriptRoot "New-ReleaseMetadata.ps1") `
    -PackageRoot $StageDirectory `
    -PackageName $PackageName `
    -PackageVersion $PackageVersion `
    -Distribution portable `
    -RepoRoot $RepoRoot

if (-not $SkipHealthCheck) {
    $healthArguments = @("--package-root", $StageDirectory, "--probe-backend")
    if (-not $SkipInferenceDependencies) { $healthArguments += "--require-inference" }
    $stagePython = Join-Path $StageDirectory "runtime\python\python.exe"
    Invoke-Native $stagePython "-B" (Join-Path $StageDirectory "tools\runtime_health.py") @healthArguments
}
& (Join-Path $ScriptRoot "Test-ReleaseLayout.ps1") `
    -PackageRoot $StageDirectory `
    -Distribution portable `
    -SkipRuntimeExecution:$SkipHealthCheck

New-Item -ItemType Directory -Force -Path $OutputDirectory | Out-Null
Remove-PackagingOutputSet -OutputDirectory $OutputDirectory -ArtifactPaths $outputArtifacts -Force:$Force
New-ReleaseZipArchive `
    -SourceDirectory $StageDirectory `
    -DestinationPath $zipPath `
    -RootDirectoryName $PortableRootDirectoryName

$zipHash = (Get-FileHash -LiteralPath $zipPath -Algorithm SHA256).Hash.ToLowerInvariant()
Set-Content -LiteralPath "$zipPath.sha256" -Value "$zipHash  $PackageName.zip" -Encoding Ascii
Copy-Item -LiteralPath (Join-Path $StageDirectory "PACKAGE-MANIFEST.json") -Destination (Join-Path $OutputDirectory "$PackageName.PACKAGE-MANIFEST.json") -Force
Copy-Item -LiteralPath (Join-Path $StageDirectory "SBOM.cdx.json") -Destination (Join-Path $OutputDirectory "$PackageName.SBOM.cdx.json") -Force
Write-Host "Portable package created: $zipPath"
Write-Host "SHA256: $zipHash"

if (-not $KeepStage) {
    Remove-PackagingOwnedDirectory -Directory $StageDirectory -Kind "portable-stage" -RepoRoot $RepoRoot
}
