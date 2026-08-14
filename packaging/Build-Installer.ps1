[CmdletBinding()]
param(
    [string]$RepoRoot,
    [string]$OutputDirectory,
    [string]$StageDirectory,
    [string]$BuildDirectory,
    [string]$DesktopExe,
    [string]$PythonRuntime,
    [string]$FfmpegDirectory,
    [string]$MiniMaxLicensePath,
    [string]$SageAttentionWheel,
    [string]$InnoSetupCompiler,
    [string]$WebViewBootstrapper,
    [switch]$SkipInferenceDependencies,
    [switch]$SkipDesktopBuild,
    [switch]$SkipHealthCheck,
    [switch]$PrepareOnly,
    [switch]$KeepStage,
    [switch]$KeepBuild,
    [switch]$Force
)

Set-StrictMode -Version Latest
$ErrorActionPreference = "Stop"

$RuntimeProfile = if ($SkipInferenceDependencies) { "core" } else { "inference" }
$DependencySet = if ($SkipInferenceDependencies) { "Base" } else { "Inference" }
$PackageName = if ($SkipInferenceDependencies) { "H3-Studio-Core-Setup-x64" } else { "H3-Studio-Setup-x64" }
$PackageVersion = "0.5.0-beta.1"
$PythonVersion = "3.11.14"
$InnoSetupVersion = "7.0.2"
$InnoSetupInstallerUrl = "https://github.com/jrsoftware/issrc/releases/download/is-7_0_2/innosetup-7.0.2-x64.exe"
$InnoSetupInstallerSha256 = "5ad54ca3def786f8f4212552e54cc6d8d61329e2d24a1cfee0571d42c2684ff1"
$WebViewBootstrapperUrl = "https://go.microsoft.com/fwlink/p/?LinkId=2124703"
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
if (-not $StageDirectory) { $StageDirectory = Join-Path $ScriptRoot ".install-stage\$PackageName" }
if (-not $BuildDirectory) { $BuildDirectory = Join-Path $ScriptRoot ".installer-build\$PackageName" }
$OutputDirectory = [IO.Path]::GetFullPath($OutputDirectory)
$StageDirectory = [IO.Path]::GetFullPath($StageDirectory)
$BuildDirectory = [IO.Path]::GetFullPath($BuildDirectory)
$OutputDirectory = Assert-SafePackagingDirectory -Directory $OutputDirectory -ProtectedPaths @($RepoRoot, $ScriptRoot)
$StageDirectory = Assert-SafePackagingDirectory -Directory $StageDirectory -ProtectedPaths @($RepoRoot, $ScriptRoot, $OutputDirectory)
$BuildDirectory = Assert-SafePackagingDirectory -Directory $BuildDirectory -ProtectedPaths @($RepoRoot, $ScriptRoot, $OutputDirectory, $StageDirectory)
Assert-PackagingPathsDoNotOverlap -First $StageDirectory -Second $OutputDirectory -Description "Installer stage and output directories"
Assert-PackagingPathsDoNotOverlap -First $BuildDirectory -Second $OutputDirectory -Description "Installer build and output directories"
Assert-PackagingPathsDoNotOverlap -First $BuildDirectory -Second $StageDirectory -Description "Installer build and stage directories"
$installerPath = Join-Path $OutputDirectory "$PackageName.exe"
$outputArtifacts = @(
    $installerPath,
    "$installerPath.sha256",
    (Join-Path $OutputDirectory "$PackageName.PACKAGE-MANIFEST.json"),
    (Join-Path $OutputDirectory "$PackageName.SBOM.cdx.json")
)
if (-not $PrepareOnly) {
    Assert-PackagingOutputSetAvailable -OutputDirectory $OutputDirectory -ArtifactPaths $outputArtifacts -Force:$Force
}
$ReleaseContentContract = Get-ReleaseContentContract -ManifestPath $ReleaseContentManifest

function Invoke-Native {
    param([Parameter(Mandatory = $true)][string]$FilePath, [Parameter(ValueFromRemainingArguments = $true)][string[]]$Arguments)
    & $FilePath @Arguments
    if ($LASTEXITCODE -ne 0) { throw "Command failed with exit code ${LASTEXITCODE}: $FilePath $($Arguments -join ' ')" }
}

function Get-InnoSetupCompiler {
    param([string]$ExplicitPath)

    if ($ExplicitPath) {
        $resolved = [IO.Path]::GetFullPath($ExplicitPath)
        if (-not (Test-Path -LiteralPath $resolved -PathType Leaf)) {
            throw "Inno Setup compiler was not found: $resolved"
        }
        return $resolved
    }

    $toolRoot = Join-Path $ScriptRoot ".tools\inno-setup-$InnoSetupVersion"
    $compiler = Join-Path $toolRoot "ISCC.exe"
    if (Test-Path -LiteralPath $compiler -PathType Leaf) { return $compiler }

    $cacheRoot = Join-Path $ScriptRoot ".cache"
    $installer = Join-Path $cacheRoot "innosetup-$InnoSetupVersion-x64.exe"
    New-Item -ItemType Directory -Force -Path $cacheRoot | Out-Null
    if (-not (Test-Path -LiteralPath $installer -PathType Leaf) -or
        (Get-FileHash -LiteralPath $installer -Algorithm SHA256).Hash.ToLowerInvariant() -ne $InnoSetupInstallerSha256) {
        Invoke-WebRequest -UseBasicParsing -Uri $InnoSetupInstallerUrl -OutFile $installer
    }
    $installerHash = (Get-FileHash -LiteralPath $installer -Algorithm SHA256).Hash.ToLowerInvariant()
    if ($installerHash -ne $InnoSetupInstallerSha256) {
        throw "Inno Setup installer hash mismatch: $installerHash"
    }

    New-Item -ItemType Directory -Force -Path $toolRoot | Out-Null
    Invoke-Native $installer "/VERYSILENT" "/SUPPRESSMSGBOXES" "/NORESTART" "/SP-" "/CURRENTUSER" "/NOICONS" "/DIR=$toolRoot"
    for ($attempt = 0; $attempt -lt 30 -and -not (Test-Path -LiteralPath $compiler -PathType Leaf); $attempt++) {
        Start-Sleep -Seconds 1
    }
    if (-not (Test-Path -LiteralPath $compiler -PathType Leaf)) {
        throw "Inno Setup compiler installation did not create: $compiler"
    }
    return $compiler
}

function Get-WebViewBootstrapper {
    param([string]$ExplicitPath)

    $bootstrapper = if ($ExplicitPath) {
        [IO.Path]::GetFullPath($ExplicitPath)
    } else {
        Join-Path $ScriptRoot ".cache\MicrosoftEdgeWebview2Setup.exe"
    }
    if (-not (Test-Path -LiteralPath $bootstrapper -PathType Leaf)) {
        New-Item -ItemType Directory -Force -Path (Split-Path -Parent $bootstrapper) | Out-Null
        Invoke-WebRequest -UseBasicParsing -Uri $WebViewBootstrapperUrl -OutFile $bootstrapper
    }
    $signature = Get-AuthenticodeSignature -LiteralPath $bootstrapper
    if ($signature.Status -ne "Valid" -or
        -not $signature.SignerCertificate -or
        $signature.SignerCertificate.Subject -notmatch 'O=Microsoft Corporation') {
        throw "WebView2 bootstrapper does not have a valid Microsoft signature: $bootstrapper"
    }
    return $bootstrapper
}

function ConvertTo-InnoValue {
    param([Parameter(Mandatory = $true)][string]$Value)
    return $Value.Replace('"', '""')
}

function Get-RelativePathCompat {
    param([string]$BasePath, [string]$ChildPath)
    $base = [IO.Path]::GetFullPath($BasePath).TrimEnd('\', '/') + [IO.Path]::DirectorySeparatorChar
    return [Uri]::UnescapeDataString(([Uri]::new($base)).MakeRelativeUri([Uri]::new([IO.Path]::GetFullPath($ChildPath))).ToString()).Replace('/', '\')
}

function Copy-SourceTree {
    param([string]$Source, [string]$Destination)
    $excluded = @(".git", ".pytest_cache", "__pycache__", ".venv", "tests", "node_modules", "target", "dist")
    New-Item -ItemType Directory -Force -Path $Destination | Out-Null
    foreach ($file in Get-ChildItem -LiteralPath $Source -Recurse -File -Force -ErrorAction SilentlyContinue) {
        $relative = Get-RelativePathCompat $Source $file.FullName
        if (($relative -split '[\\/]') | Where-Object {
                $_ -in $excluded -or
                $_ -like '.pytest-tmp-*' -or
                $_ -like '.pytest-local*' -or
                $_ -like 'dist*'
            }) { continue }
        if ($file.Extension -in @(".pyc", ".pyo")) { continue }
        if ($file.Name -match '\.(qkdownloading|partial|part|download|tmp)$') { continue }
        $packageRelative = Get-RelativePathCompat $RepoRoot $file.FullName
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

function Find-LicenseFile {
    param([string]$StartDirectory)
    $current = [IO.DirectoryInfo]::new($StartDirectory)
    for ($depth = 0; $depth -lt 3 -and $current; $depth++) {
        $candidate = Get-ChildItem -LiteralPath $current.FullName -File -ErrorAction SilentlyContinue |
            Where-Object { $_.Name -match '^(LICENSE|COPYING)(\..*)?$' } | Select-Object -First 1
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
        $packageDestination = Join-Path $Destination ($metadata.Name -replace '\.dist-info$', '')
        New-Item -ItemType Directory -Force -Path $packageDestination | Out-Null
        foreach ($license in $licenseFiles) {
            $relative = (Get-RelativePathCompat $metadata.FullName $license.FullName) -replace '[\\/]', '__'
            Copy-Item -LiteralPath $license.FullName -Destination (Join-Path $packageDestination $relative) -Force
        }
    }
}

foreach ($path in @("app", "backend", "engine", "desktop", "config", "packaging", "skills")) {
    if (-not (Test-Path -LiteralPath (Join-Path $RepoRoot $path) -PathType Container)) { throw "Repository directory is missing: $path" }
}

if (-not $DesktopExe) {
    $DesktopExe = Join-Path $RepoRoot "desktop\target\release\h3-studio.exe"
    if (-not $SkipDesktopBuild) {
        $pnpm = (Get-Command pnpm.cmd -ErrorAction SilentlyContinue).Source
        $cargo = (Get-Command cargo.exe -ErrorAction SilentlyContinue).Source
        if (-not $pnpm -or -not $cargo) {
            throw "pnpm and cargo are required to build the desktop executable. Pass -DesktopExe to use an existing release build."
        }
        Invoke-Native $pnpm --dir (Join-Path $RepoRoot "app") build
        Invoke-Native $cargo build --manifest-path (Join-Path $RepoRoot "desktop\Cargo.toml") --release
    }
}
$DesktopExe = [IO.Path]::GetFullPath($DesktopExe)
if (-not (Test-Path -LiteralPath $DesktopExe -PathType Leaf)) {
    throw "Tauri release executable is missing: $DesktopExe"
}
$desktopVersion = (Get-Item -LiteralPath $DesktopExe).VersionInfo.ProductVersion
if (-not $desktopVersion -or $desktopVersion -notmatch '^0\.5\.0([.+-]|$)') {
    throw "Tauri executable version mismatch. Expected 0.5.0-beta.1, found '$desktopVersion': $DesktopExe"
}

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
        $arguments = @("-Destination", $PythonRuntime, "-DependencySet", $DependencySet, "-Force")
        if ($SageAttentionWheel) { $arguments += @("-SageAttentionWheel", $SageAttentionWheel) }
        & (Join-Path $ScriptRoot "Build-PythonRuntime.ps1") @arguments
    }
}
$PythonRuntime = [IO.Path]::GetFullPath($PythonRuntime)
Assert-CachedPythonRuntime `
    -RuntimeRoot $PythonRuntime `
    -ScriptRoot $ScriptRoot `
    -DependencySet $DependencySet `
    -SageAttentionWheel $SageAttentionWheel `
    -SkipRuntimeProbe:$SkipHealthCheck

if (-not $FfmpegDirectory) {
    $ffmpeg = Get-Command ffmpeg.exe -ErrorAction SilentlyContinue
    if (-not $ffmpeg) { throw "FFmpeg build input was not found. Pass -FfmpegDirectory." }
    $FfmpegDirectory = Split-Path -Parent $ffmpeg.Source
}
$FfmpegDirectory = [IO.Path]::GetFullPath($FfmpegDirectory)
foreach ($name in @("ffmpeg.exe", "ffprobe.exe")) {
    if (-not (Test-Path -LiteralPath (Join-Path $FfmpegDirectory $name) -PathType Leaf)) { throw "$name is missing from $FfmpegDirectory" }
}

$StageDirectory = Initialize-PackagingOwnedDirectory `
    -Directory $StageDirectory `
    -Kind "installer-stage" `
    -RepoRoot $RepoRoot `
    -ProtectedPaths @($RepoRoot, $ScriptRoot, $OutputDirectory, $BuildDirectory) `
    -Force:$Force

Copy-Item -LiteralPath $DesktopExe -Destination (Join-Path $StageDirectory "H3-Studio.exe") -Force
Copy-SourceTree (Join-Path $RepoRoot "backend") (Join-Path $StageDirectory "backend")
Copy-SourceTree (Join-Path $RepoRoot "engine") (Join-Path $StageDirectory "engine")
Copy-SourceTree (Join-Path $RepoRoot "config") (Join-Path $StageDirectory "config")
Copy-SourceTree (Join-Path $RepoRoot "skills") (Join-Path $StageDirectory "skills")
Copy-ReleaseCustomerDocuments -RepoRoot $RepoRoot -PackageRoot $StageDirectory
Copy-AllowedRuntimeAssets -RepoRoot $RepoRoot -PackageRoot $StageDirectory -ManifestPath $ReleaseContentManifest

$runtimeDestination = Join-Path $StageDirectory "runtime\python"
New-Item -ItemType Directory -Force -Path $runtimeDestination | Out-Null
Copy-Item -Path (Join-Path $PythonRuntime "*") -Destination $runtimeDestination -Recurse -Force
Remove-StagedPythonArtifacts -RuntimeRoot $runtimeDestination
$pthPath = Join-Path $runtimeDestination "python311._pth"
$pthEntries = [Collections.Generic.List[string]]::new()
foreach ($entry in Get-Content -LiteralPath $pthPath -Encoding Ascii) { if ($entry.Trim()) { $pthEntries.Add($entry.Trim()) } }
foreach ($entry in @("..\..\backend", "..\..\engine")) { if (-not $pthEntries.Contains($entry)) { $pthEntries.Add($entry) } }
Set-Content -LiteralPath $pthPath -Value $pthEntries -Encoding Ascii

$ffmpegDestination = Join-Path $StageDirectory "tools\ffmpeg"
New-Item -ItemType Directory -Force -Path $ffmpegDestination | Out-Null
Copy-Item -LiteralPath (Join-Path $FfmpegDirectory "ffmpeg.exe"), (Join-Path $FfmpegDirectory "ffprobe.exe") -Destination $ffmpegDestination -Force
Get-ChildItem -LiteralPath $FfmpegDirectory -File -Filter "*.dll" | Copy-Item -Destination $ffmpegDestination -Force
Copy-Item -LiteralPath `
    (Join-Path $ScriptRoot "runtime_health.py"), `
    (Join-Path $ScriptRoot "Test-ReleaseLayout.ps1"), `
    (Join-Path $ScriptRoot "Test-InstalledRuntime.ps1"), `
    (Join-Path $ScriptRoot "Release-PackagingContract.ps1") `
    -Destination (Join-Path $StageDirectory "tools") -Force

$promptTemplatePath = Join-Path $RepoRoot "config\prompts\templates\full-reference-rewrite.txt"
if (-not (Test-Path -LiteralPath $promptTemplatePath -PathType Leaf)) {
    throw "Prompt template is missing: $promptTemplatePath"
}
Copy-Item -LiteralPath $promptTemplatePath -Destination (Join-Path $StageDirectory "prompt-template.md") -Force

New-Item -ItemType Directory -Force -Path `
    (Join-Path $StageDirectory "data\models"), `
    (Join-Path $StageDirectory "data\models\diffusion_models"), `
    (Join-Path $StageDirectory "data\models\vae"), `
    (Join-Path $StageDirectory "data\models\loras"), `
    (Join-Path $StageDirectory "data\models\text_encoders"), `
    (Join-Path $StageDirectory "data\library\projects") | Out-Null
$installedConfiguration = [ordered]@{
    schemaVersion = 1
    distribution = "installed"
    applicationVersion = $PackageVersion
    dataDirectory = "%LOCALAPPDATA%\MiniMax H3 Studio"
    libraryDirectory = "%USERPROFILE%\Videos\MiniMax H3 Studio\Library"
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
$installedConfiguration | ConvertTo-Json -Depth 5 | Set-Content -LiteralPath (Join-Path $StageDirectory "config\installed.json") -Encoding UTF8
Copy-Item -LiteralPath (Join-Path $ScriptRoot "FIRST-RUN-CHECKLIST.json") -Destination (Join-Path $StageDirectory "config\FIRST-RUN-CHECKLIST.json") -Force
Copy-Item -LiteralPath $DefaultModelPackageManifest -Destination (Join-Path $StageDirectory "config\model-package.manifest.json") -Force
Copy-Item -LiteralPath $ReleaseContentManifest -Destination (Join-Path $StageDirectory "config\release-content.manifest.json") -Force

$licenseRoot = Join-Path $StageDirectory "licenses"
New-Item -ItemType Directory -Force -Path $licenseRoot | Out-Null
Copy-Item -LiteralPath (Join-Path $ScriptRoot "THIRD-PARTY-NOTICES.txt"), (Join-Path $ScriptRoot "EULA.txt"), (Join-Path $ScriptRoot "APPLICABLE-REGION-NOTICE.txt") -Destination $licenseRoot -Force
if (-not $MiniMaxLicensePath) {
    $MiniMaxLicensePath = Join-Path $ScriptRoot ".cache\MiniMax-H3-LICENSE.txt"
    if (-not (Test-Path -LiteralPath $MiniMaxLicensePath -PathType Leaf)) {
        New-Item -ItemType Directory -Force -Path (Split-Path -Parent $MiniMaxLicensePath) | Out-Null
        Invoke-WebRequest -UseBasicParsing -Uri $MiniMaxLicenseUrl -OutFile $MiniMaxLicensePath
    }
}
$licenseHash = (Get-FileHash -LiteralPath $MiniMaxLicensePath -Algorithm SHA256).Hash.ToLowerInvariant()
if ($licenseHash -ne $MiniMaxLicenseSha256) { throw "MiniMax H3 license hash mismatch: $licenseHash" }
Copy-Item -LiteralPath $MiniMaxLicensePath -Destination (Join-Path $licenseRoot "MiniMax-H3-LICENSE.txt") -Force
Copy-Item -LiteralPath (Join-Path $RepoRoot ".vendor-src\Wan2GP\LICENSE.txt") -Destination (Join-Path $licenseRoot "WanGP-LICENSE.txt") -Force
$pythonLicense = Find-LicenseFile $PythonRuntime
$ffmpegLicense = Find-LicenseFile $FfmpegDirectory
if (-not $pythonLicense -or -not $ffmpegLicense) { throw "CPython or FFmpeg license input is missing." }
Copy-Item -LiteralPath $pythonLicense -Destination (Join-Path $licenseRoot "CPython-LICENSE.txt") -Force
Copy-Item -LiteralPath $ffmpegLicense -Destination (Join-Path $licenseRoot "FFmpeg-LICENSE.txt") -Force
Copy-PythonPackageLicenses $PythonRuntime (Join-Path $licenseRoot "python-packages")

$forbiddenDirectories = Get-ChildItem -LiteralPath $StageDirectory -Recurse -Directory -Force |
    Where-Object { $_.Name -match '^(gradio|gradio_client|comfy|comfyui)(-|$)' }
if ($forbiddenDirectories) {
    throw "Forbidden ComfyUI/Gradio directories found in stage: $($forbiddenDirectories.FullName -join ', ')"
}

& (Join-Path $ScriptRoot "New-ReleaseMetadata.ps1") -PackageRoot $StageDirectory -PackageName $PackageName -PackageVersion $PackageVersion -Distribution installed -RepoRoot $RepoRoot
Assert-ReleaseContentPolicy -PackageRoot $StageDirectory -ManifestPath $ReleaseContentManifest
if (-not $SkipHealthCheck) {
    $healthArguments = @((Join-Path $StageDirectory "tools\runtime_health.py"), "--package-root", $StageDirectory, "--distribution", "installed", "--probe-backend")
    if (-not $SkipInferenceDependencies) { $healthArguments += "--require-inference" }
    Invoke-Native (Join-Path $StageDirectory "runtime\python\python.exe") "-B" @healthArguments
}
& (Join-Path $ScriptRoot "Test-ReleaseLayout.ps1") `
    -PackageRoot $StageDirectory `
    -Distribution installed `
    -SkipRuntimeExecution:$SkipHealthCheck

if ($PrepareOnly) {
    Write-Host "Installer resource stage prepared: $StageDirectory"
    return
}

New-Item -ItemType Directory -Force -Path $OutputDirectory | Out-Null
Remove-PackagingOutputSet -OutputDirectory $OutputDirectory -ArtifactPaths $outputArtifacts -Force:$Force

$compiler = Get-InnoSetupCompiler -ExplicitPath $InnoSetupCompiler
$webView = Get-WebViewBootstrapper -ExplicitPath $WebViewBootstrapper
$BuildDirectory = Initialize-PackagingOwnedDirectory `
    -Directory $BuildDirectory `
    -Kind "installer-build" `
    -RepoRoot $RepoRoot `
    -ProtectedPaths @($RepoRoot, $ScriptRoot, $OutputDirectory, $StageDirectory) `
    -Force:$Force
$issPath = Join-Path $BuildDirectory "H3-Studio.iss"
$iss = @"
[Setup]
AppId={{7992D18B-C91D-4E6F-9B10-2BC6E51C360B}
AppName=MiniMax H3 Studio
AppVersion=$PackageVersion
AppVerName=MiniMax H3 Studio $PackageVersion
AppPublisher=H3 Studio
DefaultDirName={localappdata}\Programs\MiniMax H3 Studio
DefaultGroupName=MiniMax H3 Studio
DisableProgramGroupPage=yes
PrivilegesRequired=lowest
ArchitecturesAllowed=x64compatible
ArchitecturesInstallIn64BitMode=x64compatible
OutputDir=$(ConvertTo-InnoValue $OutputDirectory)
OutputBaseFilename=$PackageName
SetupIconFile=$(ConvertTo-InnoValue (Join-Path $RepoRoot "desktop\icons\icon.ico"))
LicenseFile=$(ConvertTo-InnoValue (Join-Path $ScriptRoot "EULA.txt"))
UninstallDisplayIcon={app}\H3-Studio.exe
Compression=lzma2/ultra64
SolidCompression=yes
LZMAUseSeparateProcess=yes
DiskSpanning=no
WizardStyle=modern
WizardSizePercent=120
CloseApplications=yes
RestartApplications=no
SetupLogging=yes
VersionInfoVersion=0.5.0.1
VersionInfoProductVersion=0.5.0.1
VersionInfoCompany=H3 Studio
VersionInfoDescription=MiniMax H3 Studio Installer

[Languages]
Name: "chinesesimp"; MessagesFile: "compiler:Languages\ChineseSimplified.isl"
Name: "english"; MessagesFile: "compiler:Default.isl"

[Tasks]
Name: "desktopicon"; Description: "{cm:CreateDesktopIcon}"; GroupDescription: "{cm:AdditionalIcons}"; Flags: unchecked

[Files]
Source: "$(ConvertTo-InnoValue (Join-Path $StageDirectory '*'))"; DestDir: "{app}"; Flags: ignoreversion recursesubdirs createallsubdirs
Source: "$(ConvertTo-InnoValue $webView)"; DestDir: "{tmp}"; DestName: "MicrosoftEdgeWebview2Setup.exe"; Flags: deleteafterinstall

[Icons]
Name: "{group}\MiniMax H3 Studio"; Filename: "{app}\H3-Studio.exe"
Name: "{autodesktop}\MiniMax H3 Studio"; Filename: "{app}\H3-Studio.exe"; Tasks: desktopicon

[Run]
Filename: "{tmp}\MicrosoftEdgeWebview2Setup.exe"; Parameters: "/silent /install"; StatusMsg: "Installing Microsoft Edge WebView2..."; Flags: runhidden waituntilterminated; Check: ShouldInstallWebView2
Filename: "{app}\H3-Studio.exe"; Description: "{cm:LaunchProgram,MiniMax H3 Studio}"; Flags: nowait postinstall skipifsilent

[Code]
function WebViewVersionExists(RootKey: Integer; SubKey: String): Boolean;
var
  Version: String;
begin
  Result := RegQueryStringValue(RootKey, SubKey, 'pv', Version) and (Version <> '');
end;

function ShouldInstallWebView2(): Boolean;
var
  ClientKey: String;
begin
  ClientKey := 'SOFTWARE\Microsoft\EdgeUpdate\Clients\{F3017226-FE2A-4295-8BDF-00C3A9A7E4C5}';
  Result := not (
    WebViewVersionExists(HKLM64, ClientKey) or
    WebViewVersionExists(HKLM32, ClientKey) or
    WebViewVersionExists(HKCU, ClientKey)
  );
end;
"@
Set-Content -LiteralPath $issPath -Value $iss -Encoding UTF8
Invoke-Native $compiler $issPath
if (-not (Test-Path -LiteralPath $installerPath -PathType Leaf)) { throw "Inno Setup did not produce: $installerPath" }
$hash = (Get-FileHash -LiteralPath $installerPath -Algorithm SHA256).Hash.ToLowerInvariant()
Set-Content -LiteralPath "$installerPath.sha256" -Value "$hash  $PackageName.exe" -Encoding Ascii
Copy-Item -LiteralPath (Join-Path $StageDirectory "PACKAGE-MANIFEST.json") -Destination (Join-Path $OutputDirectory "$PackageName.PACKAGE-MANIFEST.json") -Force
Copy-Item -LiteralPath (Join-Path $StageDirectory "SBOM.cdx.json") -Destination (Join-Path $OutputDirectory "$PackageName.SBOM.cdx.json") -Force
Write-Host "Installer created: $installerPath"
Write-Host "SHA256: $hash"
if (-not $KeepBuild) {
    Remove-PackagingOwnedDirectory -Directory $BuildDirectory -Kind "installer-build" -RepoRoot $RepoRoot
}
if (-not $KeepStage) {
    Remove-PackagingOwnedDirectory -Directory $StageDirectory -Kind "installer-stage" -RepoRoot $RepoRoot
}
