[CmdletBinding()]
param(
    [Parameter(Mandatory = $true)][string]$ModelRoot,
    [string]$OutputDirectory,
    [string]$ManifestPath,
    [string]$CatalogPath,
    [string]$SevenZip,
    [switch]$ManifestOnly,
    [switch]$Force
)

Set-StrictMode -Version Latest
$ErrorActionPreference = "Stop"
$ScriptRoot = Split-Path -Parent $MyInvocation.MyCommand.Path
$RepoRoot = Split-Path -Parent $ScriptRoot
if (-not $ManifestPath) { $ManifestPath = Join-Path $ScriptRoot "model-package.manifest.json" }
if (-not $CatalogPath) { $CatalogPath = Join-Path $RepoRoot "config\models.json" }
if (-not $OutputDirectory) { $OutputDirectory = Join-Path $RepoRoot "dist" }
$ModelRoot = [IO.Path]::GetFullPath($ModelRoot)
$OutputDirectory = [IO.Path]::GetFullPath($OutputDirectory)
$manifest = Get-Content -LiteralPath $ManifestPath -Raw -Encoding UTF8 | ConvertFrom-Json
$catalog = Get-Content -LiteralPath $CatalogPath -Raw -Encoding UTF8 | ConvertFrom-Json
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

$PackageName = [string](Get-ManifestProperty $manifest "package")
$CatalogPackId = [string](Get-ManifestProperty $manifest "catalogPackId")
if ([string]::IsNullOrWhiteSpace($PackageName)) { throw "Model package manifest is missing package." }
if ([string]::IsNullOrWhiteSpace($CatalogPackId)) { throw "Model package manifest is missing catalogPackId." }
$catalogPack = @($catalog.packs | Where-Object { [string]$_.id -eq $CatalogPackId }) | Select-Object -First 1
if (-not $catalogPack) { throw "Unknown catalog pack: $CatalogPackId" }
$catalogArtifacts = @($catalog.models) + @($catalog.auxiliary) + @($catalog.accelerators)
$catalogById = @{}
foreach ($artifact in $catalogArtifacts) { $catalogById[[string]$artifact.id] = $artifact }
$declaredFiles = @($manifest.models) + @($manifest.auxiliary) + @($manifest.turbo_loras)
$packIds = @($catalogPack.files | ForEach-Object { [string]$_ })
if ($packIds.Count -ne $declaredFiles.Count) { throw "Model package manifest does not match catalog pack $CatalogPackId." }
foreach ($artifactId in $packIds) {
    $catalogFile = $catalogById[$artifactId]
    $declaredMatches = @($declaredFiles | Where-Object { [string]$_.id -eq $artifactId })
    if (-not $catalogFile -or $declaredMatches.Count -ne 1) {
        throw "Model package manifest is stale for catalog entry: $artifactId"
    }
    $declared = $declaredMatches[0]
    if ([string]$declared.path -ne [string]$catalogFile.canonical_path -or
        [Int64]$declared.bytes -ne [Int64]$catalogFile.size -or
        [string]$declared.sha256 -ne [string]$catalogFile.sha256 -or
        [string](Get-ManifestProperty $declared "repository_commit") -ne [string](Get-ManifestProperty $catalogFile "source_revision") -or
        ((Get-AliasKeys $declared) -join '|') -ne ((Get-AliasKeys $catalogFile) -join '|') -or
        ((Get-AlternateArtifactKeys $declared) -join '|') -ne ((Get-AlternateArtifactKeys $catalogFile) -join '|')) {
        throw "Model package manifest is stale for catalog entry: $artifactId"
    }
}

$verified = [Collections.Generic.List[object]]::new()
$packageFiles = @($manifest.models) + @($manifest.auxiliary) + @($manifest.turbo_loras)
foreach ($model in $packageFiles) {
    $relative = ([string]$model.path).Replace('/', '\')
    $candidate = Join-Path $ModelRoot $relative
    if (-not (Test-Path -LiteralPath $candidate -PathType Leaf)) {
        $candidateNames = @(
            @((Split-Path -Leaf $relative)) + @(
                Get-ManifestProperty ($catalogById[[string]$model.id]) "aliases"
            ) |
                Where-Object { -not [string]::IsNullOrWhiteSpace([string]$_) } |
                Select-Object -Unique
        )
        foreach ($candidateName in $candidateNames) {
            $candidate = Get-ChildItem -LiteralPath $ModelRoot -Recurse -File -Filter ([string]$candidateName) |
                Select-Object -First 1 -ExpandProperty FullName
            if ($candidate) { break }
        }
    }
    if (-not $candidate -or -not (Test-Path -LiteralPath $candidate -PathType Leaf)) { throw "Model is missing: $($model.id) ($relative)" }
    $item = Get-Item -LiteralPath $candidate
    $acceptedArtifacts = @([pscustomobject]@{ size = [Int64]$model.bytes; sha256 = [string]$model.sha256 }) + @(
        @(Get-ManifestProperty $model "alternate_artifacts") | Where-Object { $null -ne $_ }
    )
    $acceptedSizes = @($acceptedArtifacts | ForEach-Object { [Int64]$_.size })
    if ($item.Length -notin $acceptedSizes) { throw "Model size mismatch: $($model.id)" }
    $hash = (Get-FileHash -LiteralPath $candidate -Algorithm SHA256).Hash.ToLowerInvariant()
    $accepted = @($acceptedArtifacts | Where-Object {
        [Int64]$_.size -eq $item.Length -and ([string]$_.sha256).ToLowerInvariant() -eq $hash
    }) | Select-Object -First 1
    if (-not $accepted) { throw "Model SHA256 mismatch: $($model.id)" }
    $verified.Add([ordered]@{ id = $model.id; source = $item.FullName; path = ([string]$model.path); bytes = $item.Length; sha256 = $hash })
}

if ($ManifestOnly) {
    $verified | ConvertTo-Json -Depth 5
    Write-Host "All model files passed size and SHA256 validation. No archive was created."
    return
}

if (-not $SevenZip) {
    $command = Get-Command 7z.exe -ErrorAction SilentlyContinue
    if (-not $command) { throw "7z.exe was not found. Pass -SevenZip." }
    $SevenZip = $command.Source
}
$stage = Join-Path $ScriptRoot ".model-stage\$PackageName"
if (Test-Path -LiteralPath $stage) {
    if (-not $Force) { throw "Model stage already exists: $stage. Use -Force." }
    Remove-Item -LiteralPath $stage -Recurse -Force
}
New-Item -ItemType Directory -Force -Path $stage | Out-Null
$hardLinkedBytes = [Int64]0
$copiedBytes = [Int64]0
foreach ($model in $verified) {
    $target = Join-Path $stage ([string]$model.path).Replace('/', '\')
    New-Item -ItemType Directory -Force -Path (Split-Path -Parent $target) | Out-Null
    $sourceRoot = [IO.Path]::GetPathRoot([IO.Path]::GetFullPath([string]$model.source))
    $targetRoot = [IO.Path]::GetPathRoot([IO.Path]::GetFullPath($target))
    $linked = $false
    if ([string]::Equals($sourceRoot, $targetRoot, [StringComparison]::OrdinalIgnoreCase)) {
        try {
            New-Item -ItemType HardLink -Path $target -Target ([string]$model.source) -ErrorAction Stop | Out-Null
            $linked = $true
            $hardLinkedBytes += [Int64]$model.bytes
            Write-Host "Staged with hard link: $($model.id)"
        }
        catch {
            if (Test-Path -LiteralPath $target) { Remove-Item -LiteralPath $target -Force }
            Write-Warning "Hard-link staging failed for $($model.id); falling back to a file copy. $($_.Exception.Message)"
        }
    }
    if (-not $linked) {
        Copy-Item -LiteralPath $model.source -Destination $target -Force
        $copiedBytes += [Int64]$model.bytes
        Write-Host "Staged with file copy: $($model.id)"
    }
}
Write-Host ("Model staging complete: {0:N2} GiB hard-linked, {1:N2} GiB copied." -f ($hardLinkedBytes / 1GB), ($copiedBytes / 1GB))
Copy-Item -LiteralPath $ManifestPath -Destination (Join-Path $stage "model-package.manifest.json") -Force
$readmeName = [string](Get-ManifestProperty $manifest "readme")
if ([string]::IsNullOrWhiteSpace($readmeName)) { $readmeName = "MODEL-PACKAGE-README.txt" }
$readmePath = Join-Path $ScriptRoot $readmeName
if (-not (Test-Path -LiteralPath $readmePath -PathType Leaf)) { throw "Model package README is missing: $readmeName" }
Copy-Item -LiteralPath $readmePath -Destination (Join-Path $stage "README.txt") -Force

$timestamp = [DateTime]::UtcNow.ToString("o")
$sbom = [ordered]@{
    bomFormat = "CycloneDX"
    specVersion = "1.5"
    serialNumber = "urn:uuid:$([Guid]::NewGuid())"
    version = 1
    metadata = [ordered]@{ timestamp = $timestamp; component = [ordered]@{ type = "data"; name = $PackageName; version = "0.5.0-beta.1" } }
    components = @($verified | ForEach-Object {
        [ordered]@{
            type = "file"
            name = $_.id
            version = "sha256:$($_.sha256)"
            hashes = @([ordered]@{ alg = "SHA-256"; content = $_.sha256 })
            properties = @([ordered]@{ name = "h3studio:path"; value = $_.path }, [ordered]@{ name = "h3studio:bytes"; value = [string]$_.bytes })
        }
    })
}
$sbom | ConvertTo-Json -Depth 10 | Set-Content -LiteralPath (Join-Path $stage "SBOM.cdx.json") -Encoding UTF8
$files = Get-ChildItem -LiteralPath $stage -Recurse -File | ForEach-Object {
    [ordered]@{
        path = $_.FullName.Substring($stage.Length + 1).Replace('\', '/')
        bytes = $_.Length
        sha256 = (Get-FileHash -LiteralPath $_.FullName -Algorithm SHA256).Hash.ToLowerInvariant()
    }
}
$packageManifest = [ordered]@{
    schemaVersion = 2
    package = $PackageName
    version = "0.5.0-beta.1"
    distribution = "model-pack"
    createdUtc = $timestamp
    modelsBundled = $true
    sourceManifestSha256 = (Get-FileHash -LiteralPath $ManifestPath -Algorithm SHA256).Hash.ToLowerInvariant()
    files = @($files)
}
$packageManifest | ConvertTo-Json -Depth 7 | Set-Content -LiteralPath (Join-Path $stage "PACKAGE-MANIFEST.json") -Encoding UTF8

New-Item -ItemType Directory -Force -Path $OutputDirectory | Out-Null
$archive = Join-Path $OutputDirectory "$PackageName.7z"
if ((Test-Path -LiteralPath $archive) -and -not $Force) { throw "Output already exists: $archive. Use -Force." }
if (Test-Path -LiteralPath $archive) { Remove-Item -LiteralPath $archive -Force }
& $SevenZip a -t7z -mx=1 -mmt=on $archive (Join-Path $stage "*")
if ($LASTEXITCODE -ne 0) { throw "7-Zip failed with exit code $LASTEXITCODE" }
$hash = (Get-FileHash -LiteralPath $archive -Algorithm SHA256).Hash.ToLowerInvariant()
Set-Content -LiteralPath "$archive.sha256" -Value "$hash  $PackageName.7z" -Encoding Ascii
Copy-Item -LiteralPath (Join-Path $stage "PACKAGE-MANIFEST.json") -Destination (Join-Path $OutputDirectory "$PackageName.PACKAGE-MANIFEST.json") -Force
Copy-Item -LiteralPath (Join-Path $stage "SBOM.cdx.json") -Destination (Join-Path $OutputDirectory "$PackageName.SBOM.cdx.json") -Force
Write-Host "Model package created: $archive"
Write-Host "SHA256: $hash"
