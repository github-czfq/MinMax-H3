[CmdletBinding()]
param(
    [Parameter(Mandatory = $true)][string]$PackageRoot,
    [Parameter(Mandatory = $true)][string]$PackageName,
    [ValidateSet("portable", "installed")][string]$Distribution = "portable",
    [string]$PackageVersion = "0.5.0-beta.1",
    [string]$RepoRoot
)

Set-StrictMode -Version Latest
$ErrorActionPreference = "Stop"

$PackageRoot = [IO.Path]::GetFullPath($PackageRoot)
if (-not $RepoRoot) {
    $RepoRoot = Split-Path -Parent (Split-Path -Parent $MyInvocation.MyCommand.Path)
}
$RepoRoot = [IO.Path]::GetFullPath($RepoRoot)
$runtimeManifestPath = Join-Path $PackageRoot "runtime\python\runtime-manifest.json"
if (-not (Test-Path -LiteralPath $runtimeManifestPath -PathType Leaf)) {
    throw "Runtime manifest is missing: $runtimeManifestPath"
}
$runtimeManifest = Get-Content -LiteralPath $runtimeManifestPath -Raw -Encoding UTF8 | ConvertFrom-Json
$runtimeDependencySet = ([string]$runtimeManifest.dependencySet).ToLowerInvariant()
if ($runtimeDependencySet -notin @("base", "inference")) {
    throw "Runtime manifest has an unsupported dependency set: $runtimeDependencySet"
}

function Get-RelativePathCompat {
    param([string]$BasePath, [string]$ChildPath)
    $base = [IO.Path]::GetFullPath($BasePath).TrimEnd('\', '/') + [IO.Path]::DirectorySeparatorChar
    $child = [IO.Path]::GetFullPath($ChildPath)
    return [Uri]::UnescapeDataString(([Uri]::new($base)).MakeRelativeUri([Uri]::new($child)).ToString())
}

function Add-Component {
    param(
        [Collections.Generic.List[object]]$Components,
        [string]$Type,
        [string]$Name,
        [string]$Version,
        [string]$Scope,
        [object[]]$Properties = @()
    )
    if (-not $Name -or -not $Version) { return }
    $ecosystemProperty = $Properties | Where-Object { $_.name -eq "h3studio:ecosystem" } | Select-Object -First 1
    $namespace = if ($ecosystemProperty) { [string]$ecosystemProperty.value } else { $Type }
    $Components.Add([ordered]@{
        type = $Type
        name = $Name
        version = $Version
        scope = $Scope
        "bom-ref" = "${namespace}:${Name}@$Version"
        properties = @($Properties)
    })
}

$components = [Collections.Generic.List[object]]::new()
Add-Component $components "application" "MiniMax H3 Studio" $PackageVersion "required" @(
    [ordered]@{ name = "h3studio:distribution"; value = $Distribution }
)

$sitePackages = Join-Path $PackageRoot "runtime\python\Lib\site-packages"
if (Test-Path -LiteralPath $sitePackages -PathType Container) {
    foreach ($metadataDir in Get-ChildItem -LiteralPath $sitePackages -Directory -Filter "*.dist-info" | Sort-Object Name) {
        $metadataPath = Join-Path $metadataDir.FullName "METADATA"
        if (-not (Test-Path -LiteralPath $metadataPath -PathType Leaf)) { continue }
        $name = $null
        $version = $null
        $license = $null
        foreach ($line in Get-Content -LiteralPath $metadataPath -Encoding UTF8) {
            if (-not $name -and $line -match '^Name:\s*(.+)$') { $name = $Matches[1].Trim(); continue }
            if (-not $version -and $line -match '^Version:\s*(.+)$') { $version = $Matches[1].Trim(); continue }
            if (-not $license -and $line -match '^License:\s*(.+)$') { $license = $Matches[1].Trim(); continue }
            if ($name -and $version -and $license) { break }
        }
        $properties = @([ordered]@{ name = "h3studio:ecosystem"; value = "pypi" })
        if ($license -and $license -ne "UNKNOWN") {
            $properties += [ordered]@{ name = "h3studio:declared-license"; value = $license }
        }
        Add-Component $components "library" $name $version "required" $properties
    }
}

$cargoLock = Join-Path $RepoRoot "desktop\Cargo.lock"
if (Test-Path -LiteralPath $cargoLock -PathType Leaf) {
    $cargoName = $null
    $cargoVersion = $null
    $cargoSource = $null
    foreach ($line in @(Get-Content -LiteralPath $cargoLock -Encoding UTF8) + "[[package]]") {
        if ($line -eq "[[package]]") {
            if ($cargoName -and $cargoVersion) {
                $properties = @([ordered]@{ name = "h3studio:ecosystem"; value = "cargo" })
                if ($cargoSource) { $properties += [ordered]@{ name = "h3studio:source"; value = $cargoSource } }
                Add-Component $components "library" $cargoName $cargoVersion "required" $properties
            }
            $cargoName = $null
            $cargoVersion = $null
            $cargoSource = $null
            continue
        }
        if (-not $cargoName -and $line -match '^name = "(.+)"$') { $cargoName = $Matches[1]; continue }
        if (-not $cargoVersion -and $line -match '^version = "(.+)"$') { $cargoVersion = $Matches[1]; continue }
        if (-not $cargoSource -and $line -match '^source = "(.+)"$') { $cargoSource = $Matches[1] }
    }
}

$frontendLock = Join-Path $RepoRoot "app\pnpm-lock.yaml"
if (Test-Path -LiteralPath $frontendLock -PathType Leaf) {
    $inPackages = $false
    foreach ($line in Get-Content -LiteralPath $frontendLock -Encoding UTF8) {
        if ($line -eq "packages:") { $inPackages = $true; continue }
        if ($line -eq "snapshots:") { $inPackages = $false; break }
        if (-not $inPackages -or $line -notmatch "^  '?(.+@[^:']+)'?:$") { continue }
        $key = $Matches[1]
        $separator = $key.LastIndexOf('@')
        if ($separator -le 0) { continue }
        $name = $key.Substring(0, $separator)
        $version = $key.Substring($separator + 1)
        Add-Component $components "library" $name $version "required" @(
            [ordered]@{ name = "h3studio:ecosystem"; value = "npm" }
        )
    }
} else {
    $frontendPackage = Join-Path $RepoRoot "app\package.json"
    if (Test-Path -LiteralPath $frontendPackage -PathType Leaf) {
        $frontend = Get-Content -LiteralPath $frontendPackage -Raw -Encoding UTF8 | ConvertFrom-Json
        foreach ($section in @("dependencies", "devDependencies")) {
            $table = $frontend.$section
            if (-not $table) { continue }
            foreach ($property in $table.PSObject.Properties | Sort-Object Name) {
                Add-Component $components "library" $property.Name ([string]$property.Value) "required" @(
                    [ordered]@{ name = "h3studio:ecosystem"; value = "npm" }
                )
            }
        }
    }
}

$ffmpeg = Join-Path $PackageRoot "tools\ffmpeg\ffmpeg.exe"
if (Test-Path -LiteralPath $ffmpeg -PathType Leaf) {
    $versionLine = (& $ffmpeg -version 2>$null | Select-Object -First 1)
    $version = if ($versionLine -match '^ffmpeg version\s+([^\s]+)') { $Matches[1] } else { "bundled" }
    Add-Component $components "application" "FFmpeg" $version "required"
}

$serial = "urn:uuid:$([Guid]::NewGuid())"
$timestamp = [DateTime]::UtcNow.ToString("o")
$sbom = [ordered]@{
    bomFormat = "CycloneDX"
    specVersion = "1.5"
    serialNumber = $serial
    version = 1
    metadata = [ordered]@{
        timestamp = $timestamp
        tools = @([ordered]@{ vendor = "H3 Studio"; name = "New-ReleaseMetadata.ps1"; version = $PackageVersion })
        component = [ordered]@{ type = "application"; name = $PackageName; version = $PackageVersion }
        properties = @(
            [ordered]@{ name = "h3studio:models-bundled"; value = "false" },
            [ordered]@{ name = "h3studio:runtime-dependency-set"; value = $runtimeDependencySet },
            [ordered]@{ name = "h3studio:source-repository"; value = "MiniMax H3 Studio local workspace" }
        )
    }
    components = @($components | Sort-Object { $_.name }, { $_.version })
}
$sbomPath = Join-Path $PackageRoot "SBOM.cdx.json"
$sbom | ConvertTo-Json -Depth 12 | Set-Content -LiteralPath $sbomPath -Encoding UTF8

$manifestPath = Join-Path $PackageRoot "PACKAGE-MANIFEST.json"
$files = foreach ($file in Get-ChildItem -LiteralPath $PackageRoot -Recurse -File -Force | Sort-Object FullName) {
    if ($file.FullName -eq $manifestPath -or $file.Name -match '\.(tmp|partial|part)$') { continue }
    [ordered]@{
        path = (Get-RelativePathCompat $PackageRoot $file.FullName).Replace('\', '/')
        bytes = $file.Length
        sha256 = (Get-FileHash -LiteralPath $file.FullName -Algorithm SHA256).Hash.ToLowerInvariant()
    }
}
$modelManifest = Join-Path $PackageRoot "config\model-package.manifest.json"
$engineRequirements = Join-Path $RepoRoot "engine\requirements-runtime.txt"
$packageManifest = [ordered]@{
    schemaVersion = 2
    package = $PackageName
    version = $PackageVersion
    distribution = $Distribution
    architecture = "x86_64-pc-windows-msvc"
    createdUtc = $timestamp
    modelsBundled = $false
    runtimePolicy = [ordered]@{
        python = "bundled-only"
        ffmpeg = "bundled-only"
        dependencySet = $runtimeDependencySet
        systemFallback = $false
    }
    modelPackageManifestSha256 = if (Test-Path -LiteralPath $modelManifest) {
        (Get-FileHash -LiteralPath $modelManifest -Algorithm SHA256).Hash.ToLowerInvariant()
    } else { $null }
    engineRequirementsSha256 = if (Test-Path -LiteralPath $engineRequirements) {
        (Get-FileHash -LiteralPath $engineRequirements -Algorithm SHA256).Hash.ToLowerInvariant()
    } else { $null }
    sbom = "SBOM.cdx.json"
    files = @($files)
}
$packageManifest | ConvertTo-Json -Depth 8 | Set-Content -LiteralPath $manifestPath -Encoding UTF8

Write-Host "Release metadata created: $manifestPath"
Write-Host "SBOM created: $sbomPath"
