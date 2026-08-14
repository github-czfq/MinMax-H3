[CmdletBinding()]
param(
    [Parameter(Mandatory = $true)][string]$PackageRoot,
    [ValidateSet("portable", "installed")][string]$Distribution = "portable",
    [switch]$SkipRuntimeExecution,
    [switch]$SkipManifestHashes
)

Set-StrictMode -Version Latest
$ErrorActionPreference = "Stop"
$PackageRoot = [IO.Path]::GetFullPath($PackageRoot)
$ScriptRoot = Split-Path -Parent $MyInvocation.MyCommand.Path
$packagingContractPath = Join-Path $ScriptRoot "Release-PackagingContract.ps1"
if (-not (Test-Path -LiteralPath $packagingContractPath -PathType Leaf)) {
    throw "Release packaging contract is missing: $packagingContractPath"
}
. $packagingContractPath
$releaseContentManifestPath = Join-Path $PackageRoot "config\release-content.manifest.json"

function Assert-File {
    param([string]$RelativePath)
    $path = Join-Path $PackageRoot $RelativePath
    if (-not (Test-Path -LiteralPath $path -PathType Leaf)) {
        throw "Release file is missing: $RelativePath"
    }
    return $path
}

function Get-RelativePathCompat {
    param([string]$BasePath, [string]$ChildPath)
    $base = [IO.Path]::GetFullPath($BasePath).TrimEnd('\', '/') + [IO.Path]::DirectorySeparatorChar
    $child = [IO.Path]::GetFullPath($ChildPath)
    return [Uri]::UnescapeDataString(([Uri]::new($base)).MakeRelativeUri([Uri]::new($child)).ToString())
}

$required = @(
    "H3-Studio.exe",
    "backend\h3studio_backend\__main__.py",
    "engine\h3_engine\__init__.py",
    "engine\h3_engine\vendor_wangp_h3\.h3-studio-wangp-commit",
    "engine\h3_engine\vendor_wangp_h3\VENDOR_MANIFEST.json",
    "engine\h3_engine\vendor_wangp_h3\LICENSE.wangp.txt",
    "runtime\python\python.exe",
    "runtime\python\python311._pth",
    "runtime\python\runtime-manifest.json",
    "tools\ffmpeg\ffmpeg.exe",
    "tools\ffmpeg\ffprobe.exe",
    "licenses\EULA.txt",
    "licenses\APPLICABLE-REGION-NOTICE.txt",
    "licenses\THIRD-PARTY-NOTICES.txt",
    "licenses\MiniMax-H3-LICENSE.txt",
    "licenses\WanGP-LICENSE.txt",
    "licenses\CPython-LICENSE.txt",
    "licenses\FFmpeg-LICENSE.txt",
    "config\FIRST-RUN-CHECKLIST.json",
    "config\models.json",
    "config\model-package.manifest.json",
    "config\release-content.manifest.json",
    "config\prompts\official\minimax-h3\SKILL.md",
    "config\prompts\official\minimax-h3\SOURCE.md",
    "config\prompts\official\minimax-h3\style-skills.json",
    "config\prompts\official\minimax-h3\references\base-en.txt",
    "config\prompts\official\minimax-h3\references\ref-en.txt",
    "docs\USER-GUIDE.md",
    "docs\MODELS.md",
    "docs\DATA-STORAGE.md",
    "docs\LICENSES.md",
    "docs\PROMPT-ASSISTANT-ZH-CN.md",
    "config\prompts\custom\catalog.json",
    "skills\h3-personal-video-director\SKILL.md",
    "skills\h3-personal-video-director\agents\openai.yaml",
    "skills\h3-personal-video-director\assets\project-packet.template.yaml",
    "skills\h3-personal-video-director\assets\creator-profile.template.yaml",
    "skills\h3-personal-video-director\assets\character-bible.template.yaml",
    "skills\h3-personal-video-director\assets\continuity-ledger.template.yaml",
    "skills\h3-personal-video-director\references\h3-mode-routing.md",
    "skills\h3-personal-video-director\references\industry-playbooks.md",
    "skills\h3-personal-video-director\references\multimodal-reference-design.md",
    "skills\h3-personal-video-director\references\short-drama-showrunner.md",
    "skills\h3-personal-video-director\references\digital-human-and-mv.md",
    "skills\h3-personal-video-director\references\quality-and-iteration.md",
    "prompt-template.md",
    "SBOM.cdx.json",
    "PACKAGE-MANIFEST.json"
)
$required += @($ReleaseCustomerDocuments | ForEach-Object { "docs\$_" })
$required += $ReleasePortableRootDocument
if ($Distribution -eq "portable") {
    $required += @(
        "Start-H3-Studio.cmd",
        "Start-H3-Studio.ps1",
        "config\portable.json",
        "outputs\README.txt",
        "tools\runtime_health.py",
        "tools\Test-PortableRuntime.ps1"
    )
} else {
    $required += @(
        "config\installed.json",
        "tools\runtime_health.py",
        "tools\Test-ReleaseLayout.ps1",
        "tools\Test-InstalledRuntime.ps1",
        "tools\Release-PackagingContract.ps1"
    )
}
foreach ($relative in $required) { Assert-File $relative | Out-Null }
if ($Distribution -eq "portable") {
    foreach ($launcherName in @("Start-H3-Studio.ps1", "Start-H3-Studio.cmd")) {
        $sourceLauncher = Join-Path $ScriptRoot $launcherName
        if (-not (Test-Path -LiteralPath $sourceLauncher -PathType Leaf)) {
            throw "Packaging launcher source is missing: $sourceLauncher"
        }
        $sourceHash = (Get-FileHash -LiteralPath $sourceLauncher -Algorithm SHA256).Hash
        $packageHash = (Get-FileHash -LiteralPath (Join-Path $PackageRoot $launcherName) -Algorithm SHA256).Hash
        if ($sourceHash -ne $packageHash) {
            throw "Portable launcher does not match packaging source: $launcherName"
        }
    }
}
$requiredModelDirectories = @(
    "data\models\diffusion_models",
    "data\models\vae",
    "data\models\loras",
    "data\models\text_encoders"
)
foreach ($relative in $requiredModelDirectories) {
    if (-not (Test-Path -LiteralPath (Join-Path $PackageRoot $relative) -PathType Container)) {
        throw "Release model classification directory is missing: $relative"
    }
}
if ($Distribution -eq "portable" -and -not (Test-Path -LiteralPath (Join-Path $PackageRoot "outputs\projects") -PathType Container)) {
    throw "Portable release output directory is missing: outputs\projects"
}
$allowedModelDirectories = @($requiredModelDirectories | ForEach-Object { $_.Replace('\', '/') })
$unexpectedModelDirectories = @(
    Get-ChildItem -LiteralPath (Join-Path $PackageRoot "data\models") -Recurse -Directory -Force |
        Where-Object {
            $relative = (Get-RelativePathCompat $PackageRoot $_.FullName).Replace('\', '/')
            $relative -notin $allowedModelDirectories
        }
)
if ($unexpectedModelDirectories.Count) {
    throw "Release contains unexpected or user-named model directories: $($unexpectedModelDirectories.FullName -join ', ')"
}
$modelFiles = @(
    Get-ChildItem -LiteralPath (Join-Path $PackageRoot "data\models") -Recurse -File -Force
)
if ($modelFiles.Count) {
    throw "Release model classification directories must be empty: $($modelFiles.FullName -join ', ')"
}

$customSkillCatalog = Get-Content -LiteralPath (Join-Path $PackageRoot "config\prompts\custom\catalog.json") -Raw -Encoding UTF8 | ConvertFrom-Json
$expectedSkillIds = @(
    "h3-personal-video-director",
    "h3-commercial-video-director",
    "h3-short-drama-showrunner",
    "h3-digital-human-mv-director",
    "h3-multimodal-reference-director",
    "h3-render-iteration-director"
)
$validModes = @("t2v", "first_frame", "last_frame", "first_last_frame", "ref2va")
$catalogItems = @($customSkillCatalog.items)
$catalogIds = @($catalogItems | ForEach-Object { [string]$_.id })
if ($customSkillCatalog.schema_version -ne 1 -or
    $catalogItems.Count -ne $expectedSkillIds.Count -or
    @($catalogIds | Select-Object -Unique).Count -ne $catalogIds.Count -or
    (@($catalogIds | Sort-Object) -join '|') -ne (@($expectedSkillIds | Sort-Object) -join '|')) {
    throw "Custom prompt Skill catalog does not contain the exact supported Skill set."
}
foreach ($skill in $catalogItems) {
    $entrypoint = [string]$skill.entrypoint
    $allowedModes = @($skill.allowed_modes | ForEach-Object { [string]$_ })
    if (-not $allowedModes.Count -or
        @($allowedModes | Select-Object -Unique).Count -ne $allowedModes.Count -or
        @($allowedModes | Where-Object { $_ -notin $validModes }).Count) {
        throw "Custom prompt Skill has invalid allowed_modes: $($skill.id)"
    }
    if ([string]::IsNullOrWhiteSpace($entrypoint) -or
        [IO.Path]::IsPathRooted($entrypoint) -or
        $entrypoint -match '(^|[\\/])\.\.([\\/]|$)' -or
        [IO.Path]::GetFileName($entrypoint) -cne "SKILL.md") {
        throw "Custom prompt Skill entrypoint is unsafe: $entrypoint"
    }
    Assert-File ($entrypoint -replace '/', '\') | Out-Null
}

$modelPackageManifestPath = Join-Path $PackageRoot "config\model-package.manifest.json"
$modelPackageManifest = Get-Content -LiteralPath $modelPackageManifestPath -Raw -Encoding UTF8 | ConvertFrom-Json
if ([string]$modelPackageManifest.catalogPackId -ne "h3-all-modes") {
    throw "Release application package must embed the all-mode model manifest."
}
$modelPackageIds = @(
    @($modelPackageManifest.models) + @($modelPackageManifest.auxiliary) + @($modelPackageManifest.turbo_loras) |
        ForEach-Object { [string]$_.id }
)
foreach ($requiredModelId in @(
    "ref2va_full_int8",
    "fl2va_pruned_int8",
    "turbo_lightx2v_rank21",
    "turbo_lightx2v_ref_rank20",
    "turbo_ema_ckpt850",
    "turbo_ckpt500"
)) {
    if ($requiredModelId -notin $modelPackageIds) {
        throw "Release model manifest is missing the all-mode artifact: $requiredModelId"
    }
}
if ("ref2va_pruned_int8" -in $modelPackageIds) {
    throw "Release application package embedded the legacy pruned Ref2VA manifest."
}

Assert-ReleaseContentPolicy -PackageRoot $PackageRoot -ManifestPath $releaseContentManifestPath
Assert-ReleasePackageTextProvenance -PackageRoot $PackageRoot

$manifestPath = Join-Path $PackageRoot "PACKAGE-MANIFEST.json"
$manifest = Get-Content -LiteralPath $manifestPath -Raw -Encoding UTF8 | ConvertFrom-Json
if ($manifest.distribution -ne $Distribution -or $manifest.modelsBundled -ne $false) {
    throw "PACKAGE-MANIFEST.json has the wrong distribution or model policy."
}
$manifestPaths = @($manifest.files | ForEach-Object { ([string]$_.path).Replace('\', '/') })
if (@($manifestPaths | Select-Object -Unique).Count -ne $manifestPaths.Count) {
    throw "PACKAGE-MANIFEST.json contains duplicate file paths."
}
foreach ($relative in @($required | Where-Object {
    $_ -eq "config\prompts\custom\catalog.json" -or $_ -like "skills\*" -or $_ -like "docs\*"
})) {
    $manifestRelative = $relative.Replace('\', '/')
    if ($manifestRelative -notin $manifestPaths) {
        throw "PACKAGE-MANIFEST.json does not include required prompt Skill file: $relative"
    }
}
$modelPackageManifestHash = (Get-FileHash -LiteralPath $modelPackageManifestPath -Algorithm SHA256).Hash.ToLowerInvariant()
if ([string]$manifest.modelPackageManifestSha256 -ne $modelPackageManifestHash) {
    throw "PACKAGE-MANIFEST.json does not fingerprint the embedded all-mode model manifest."
}
if ($manifest.runtimePolicy.systemFallback -ne $false -or
    $manifest.runtimePolicy.python -ne "bundled-only" -or
    $manifest.runtimePolicy.ffmpeg -ne "bundled-only") {
    throw "Release manifest does not enforce bundled-only Python and FFmpeg."
}
$runtimeManifest = Get-Content -LiteralPath (Join-Path $PackageRoot "runtime\python\runtime-manifest.json") -Raw -Encoding UTF8 | ConvertFrom-Json
$runtimeDependencySet = ([string]$runtimeManifest.dependencySet).ToLowerInvariant()
if ($runtimeDependencySet -eq "inference") {
    Assert-File "runtime\python\Scripts\ninja.exe" | Out-Null
}
$runtimeScriptsRoot = Join-Path $PackageRoot "runtime\python\Scripts"
$unexpectedRuntimeScripts = @(
    Get-ChildItem -LiteralPath $runtimeScriptsRoot -File -Force -ErrorAction SilentlyContinue |
        Where-Object { $_.Name -ine "ninja.exe" }
)
if ($unexpectedRuntimeScripts.Count) {
    throw "Release contains host-bound Python console launchers: $($unexpectedRuntimeScripts.Name -join ', ')"
}
if ($runtimeDependencySet -notin @("base", "inference") -or
    [string]$manifest.runtimePolicy.dependencySet -ne $runtimeDependencySet) {
    throw "Release manifest does not match the bundled runtime dependency set."
}
if (-not $SkipManifestHashes) {
    foreach ($record in $manifest.files) {
        $path = Join-Path $PackageRoot ([string]$record.path).Replace('/', '\')
        if (-not (Test-Path -LiteralPath $path -PathType Leaf)) {
            throw "Manifest references a missing file: $($record.path)"
        }
        $actual = (Get-FileHash -LiteralPath $path -Algorithm SHA256).Hash.ToLowerInvariant()
        if ($actual -ne ([string]$record.sha256).ToLowerInvariant()) {
            throw "Manifest hash mismatch: $($record.path)"
        }
    }
}

if ($Distribution -eq "portable") {
    $configuration = Get-Content -LiteralPath (Join-Path $PackageRoot "config\portable.json") -Raw -Encoding UTF8 | ConvertFrom-Json
    if ([IO.Path]::IsPathRooted([string]$configuration.dataDirectory) -or
        [IO.Path]::IsPathRooted([string]$configuration.libraryDirectory) -or
        [string]$configuration.libraryDirectory -ne "outputs" -or
        @($configuration.externalModelRoots).Count -ne 0 -or
        @($configuration.modelMirrors).Count -ne 0) {
        throw "Portable configuration must use a relative data directory and contain no build-machine model roots or mirrors."
    }
    $launcher = Get-Content -LiteralPath (Join-Path $PackageRoot "Start-H3-Studio.ps1") -Raw -Encoding UTF8
    foreach ($requiredText in @("H3_STUDIO_DISTRIBUTION", "H3_STUDIO_RELEASE_STRICT", "H3_STUDIO_FFMPEG_DIR")) {
        if ($launcher -notmatch $requiredText) { throw "Portable launcher is missing strict runtime setting: $requiredText" }
    }
} else {
    $configuration = Get-Content -LiteralPath (Join-Path $PackageRoot "config\installed.json") -Raw -Encoding UTF8 | ConvertFrom-Json
    if ($configuration.distribution -ne "installed" -or $configuration.runtime.systemFallback -ne $false) {
        throw "Installed configuration does not enforce the release runtime policy."
    }
}
$expectedRuntimeProfile = if ($runtimeDependencySet -eq "base") { "core" } else { "inference" }
if ([string]$configuration.runtime.dependencySet -ne $runtimeDependencySet -or
    [string]$configuration.runtimeProfile -ne $expectedRuntimeProfile) {
    throw "Release configuration does not identify the bundled runtime profile."
}

if (-not $SkipRuntimeExecution) {
    $python = Join-Path $PackageRoot "runtime\python\python.exe"
    $version = (& $python -I -B -c "import platform; print(platform.python_version())")
    if ($LASTEXITCODE -ne 0 -or $version -ne "3.11.14") {
        throw "Bundled Python execution failed or returned the wrong version: $version"
    }
    foreach ($tool in @("ffmpeg.exe", "ffprobe.exe")) {
        & (Join-Path $PackageRoot "tools\ffmpeg\$tool") -version *> $null
        if ($LASTEXITCODE -ne 0) { throw "Bundled media tool failed: $tool" }
    }
}

$actualPaths = @(
    Get-ChildItem -LiteralPath $PackageRoot -Recurse -File -Force |
        Where-Object { [IO.Path]::GetFullPath($_.FullName) -ne [IO.Path]::GetFullPath($manifestPath) } |
        ForEach-Object { (Get-RelativePathCompat $PackageRoot $_.FullName).Replace('\', '/') }
)
$installerGeneratedPaths = if ($Distribution -eq "installed") {
    @("unins000.dat", "unins000.exe")
} else {
    @()
}
$manifestPathSet = @{}
foreach ($path in $manifestPaths) { $manifestPathSet[$path] = $true }
$actualPathSet = @{}
foreach ($path in $actualPaths) { $actualPathSet[$path] = $true }
$unlisted = @(
    $actualPaths |
        Where-Object { -not $manifestPathSet.ContainsKey($_) -and $_ -notin $installerGeneratedPaths } |
        Sort-Object -Unique
)
$missingFromStage = @($manifestPaths | Where-Object { -not $actualPathSet.ContainsKey($_) } | Sort-Object -Unique)
if ($unlisted.Count -or $missingFromStage.Count) {
    $details = @()
    if ($unlisted.Count) { $details += "unlisted: $($unlisted -join ', ')" }
    if ($missingFromStage.Count) { $details += "missing: $($missingFromStage -join ', ')" }
    throw "PACKAGE-MANIFEST.json file set does not match the release contents: $($details -join '; ')"
}

$forbiddenStateFiles = @(
    Get-ChildItem -LiteralPath $PackageRoot -Recurse -File -Force |
        Where-Object {
            $relative = (Get-RelativePathCompat $PackageRoot $_.FullName).Replace('\', '/')
            $relative -match '^data/' -or
            ($relative -match '^outputs/' -and $relative -ne 'outputs/README.txt') -or
            $_.Name -match '^(library|h3_studio)\.sqlite3(?:-(wal|shm))?$' -or
            $_.Name -match '^(acceptance|director_api|model-libraries|runninghub_api|storage)\.json$' -or
            $_.Name -match '^\.env(?:\..*)?$' -or
            $_.Extension -match '^\.(?:db|sqlite|sqlite3|wal|shm|log|mp4|webm|mov|mkv|avi|wav|mp3|m4a|flac|aac)$' -or
            ($relative -notmatch '^runtime/python/' -and
                $relative -match '(^|/)(?:acceptance|screenshots?|test-results?|playwright-report|\.pytest[^/]*|\.race-temp)(/|$)') -or
            $relative -match '^runtime/python/.*\.(pyc|pyo)$' -or
            $relative -match '^runtime/python/(?:.*/)?(?:test|tests)/'
        }
)
if ($forbiddenStateFiles) {
    throw "Release contains user state or credentials: $($forbiddenStateFiles.FullName -join ', ')"
}
$forbiddenStateDirectories = @(
    Get-ChildItem -LiteralPath $PackageRoot -Recurse -Directory -Force |
        Where-Object {
            $relative = (Get-RelativePathCompat $PackageRoot $_.FullName).Replace('\', '/')
            $relative -match '^data/library/(?:\.trash|projects/legacy-import)(/|$)' -or
            $relative -match '^outputs/projects/.+' -or
            ($relative -notmatch '^runtime/python/' -and
                $relative -match '(^|/)(?:acceptance|screenshots?|test-results?|playwright-report|\.pytest[^/]*|\.race-temp)(/|$)') -or
            $relative -match '^(backend|engine)/.*__pycache__(/|$)' -or
            $relative -match '^runtime/python/(?:.*/)?(?:__pycache__|\.pytest_cache|test|tests)(/|$)' -or
            $_.Name -match '^(gradio|gradio_client|comfy|comfyui)(-|$)'
        }
)
if ($forbiddenStateDirectories) {
    throw "Release contains generated state directories: $($forbiddenStateDirectories.FullName -join ', ')"
}

$unneededRuntimePaths = @(
    "runtime\python\Lib\site-packages\accelerate\test_utils",
    "runtime\python\Lib\site-packages\annotated_types\test_cases.py",
    "runtime\python\Lib\site-packages\numpy\conftest.py",
    "runtime\python\Lib\site-packages\numpy\distutils\checks\test_flags.c",
    "runtime\python\Lib\site-packages\transformers\testing_utils.py",
    "runtime\python\tcl\tix8.4.3\demos"
)
$unneededRuntimeArtifacts = @(
    $unneededRuntimePaths |
        ForEach-Object { Join-Path $PackageRoot $_ } |
        Where-Object { Test-Path -LiteralPath $_ }
)
if ($unneededRuntimeArtifacts) {
    throw "Release contains development-only dependency artifacts: $($unneededRuntimeArtifacts -join ', ')"
}

$forbiddenFirstPartyPaths = @(
    Get-ChildItem -LiteralPath $PackageRoot -Recurse -Force |
        Where-Object {
            $relative = (Get-RelativePathCompat $PackageRoot $_.FullName).Replace('\', '/')
            $relative -match '^(?:backend|engine)/(?:pyproject\.toml|README\.md|\.gitignore)$' -or
            $relative -match '^(?:backend|engine)/.*\.egg-info(?:/|$)' -or
            $relative -match '^tools/(?:Test-ReleaseLayout|New-ReleaseMetadata|Release-PackagingContract)\.ps1$'
        }
)
if ($forbiddenFirstPartyPaths) {
    throw "Release contains internal development or packaging files: $($forbiddenFirstPartyPaths.FullName -join ', ')"
}

$secretLiteralPatterns = [ordered]@{
    huggingFace = '(?<![A-Za-z0-9_])hf_[A-Za-z0-9]{20,}(?![A-Za-z0-9_])'
    openAiStyle = '(?<![A-Za-z0-9_])(?:sk-(?:(?:proj|admin|svcacct)-[A-Za-z0-9_-]{20,}|ant-[A-Za-z0-9_-]{20,}|[A-Za-z0-9]{20,})|(?:rk|pk|sess)-[A-Za-z0-9_-]{20,})(?![A-Za-z0-9_])'
    githubClassic = '(?<![A-Za-z0-9_])gh[pousr]_[A-Za-z0-9]{20,}(?![A-Za-z0-9_])'
    githubFineGrained = '(?<![A-Za-z0-9_])github_pat_[A-Za-z0-9_]{20,}(?![A-Za-z0-9_])'
    gitLab = '(?<![A-Za-z0-9_])glpat-[A-Za-z0-9_-]{20,}(?![A-Za-z0-9_])'
    slack = '(?<![A-Za-z0-9_])xox[baprs]-[A-Za-z0-9-]{20,}(?![A-Za-z0-9_])'
    awsAccessKey = '(?<![A-Za-z0-9])[A](?:KIA|SIA)[A-Z0-9]{16}(?![A-Za-z0-9])'
    googleApiKey = '(?<![A-Za-z0-9_-])AIza[0-9A-Za-z_-]{35}(?![A-Za-z0-9_-])'
    stripe = '(?<![A-Za-z0-9_])(?:sk|rk)_(?:live|test)_[A-Za-z0-9]{16,}(?![A-Za-z0-9_])'
    pypi = '(?<![A-Za-z0-9_-])pypi-[A-Za-z0-9_-]{50,}(?![A-Za-z0-9_-])'
    npm = '(?<![A-Za-z0-9_])npm_[A-Za-z0-9]{30,}(?![A-Za-z0-9_])'
    jwt = '(?<![A-Za-z0-9_-])eyJ[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}(?![A-Za-z0-9_-])'
    bearerToken = '(?i)(?:bearer\s+|[?&]token=)[A-Za-z0-9._~-]{20,}'
    privateKey = '-----BEGIN (?:RSA |EC |OPENSSH )?PRIVATE KEY-----'
}
$secretTextExtensions = @(
    '.bat', '.cfg', '.cmd', '.conf', '.css', '.csv', '.htm', '.html', '.ini', '.js', '.json',
    '.md', '.mjs', '.ps1', '.pth', '.py', '.pyi', '.rst', '.toml', '.ts', '.tsx', '.txt',
    '.xml', '.yaml', '.yml'
)
$secretLiteralFindings = [Collections.Generic.List[string]]::new()
foreach ($file in Get-ChildItem -LiteralPath $PackageRoot -Recurse -File -Force) {
    $isMetadataText = [string]::IsNullOrEmpty($file.Extension) -or $file.Name -in @('METADATA', 'WHEEL', 'DELVEWHEEL')
    if ($file.Name -ieq 'RECORD') { continue }
    if (($file.Extension.ToLowerInvariant() -notin $secretTextExtensions -and -not $isMetadataText) -or $file.Length -gt 16MB) { continue }
    $content = Get-Content -LiteralPath $file.FullName -Raw -Encoding UTF8 -ErrorAction SilentlyContinue
    if ($null -eq $content) { continue }
    foreach ($entry in $secretLiteralPatterns.GetEnumerator()) {
        if ($content -match $entry.Value) {
            $relative = (Get-RelativePathCompat $PackageRoot $file.FullName).Replace('\', '/')
            $secretLiteralFindings.Add("$relative [$($entry.Key)]")
        }
    }
}
if ($secretLiteralFindings.Count) {
    throw "Release contains credential-like literal values: $($secretLiteralFindings -join ', ')"
}

Write-Host "Release layout passed: $Distribution at $PackageRoot"
