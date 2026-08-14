param(
    [string]$Manifest = (Join-Path $PSScriptRoot '..\config\models.json'),
    [string[]]$Roots,
    [switch]$HashAll
)

$ErrorActionPreference = 'Stop'
$root = (Resolve-Path (Join-Path $PSScriptRoot '..')).Path
$config = Get-Content -LiteralPath $Manifest -Raw -Encoding UTF8 | ConvertFrom-Json
$managed = Join-Path $root $config.search_roots.managed
$scanRoots = @($managed)
if ($Roots) {
    $scanRoots += $Roots
} elseif ($env:H3_MODEL_ROOTS) {
    $scanRoots += $env:H3_MODEL_ROOTS.Split(';', [System.StringSplitOptions]::RemoveEmptyEntries)
}
$scanRoots = @($scanRoots | ForEach-Object { [IO.Path]::GetFullPath($_) } | Select-Object -Unique)

function Get-ArtifactVariants([object]$Artifact) {
    $variants = [Collections.Generic.List[object]]::new()
    $variants.Add([pscustomobject]@{
        size = [Int64]$Artifact.size
        sha256 = ([string]$Artifact.sha256).ToLowerInvariant()
    })
    $alternateProperty = $Artifact.PSObject.Properties['alternate_artifacts']
    if ($null -ne $alternateProperty) {
        foreach ($alternate in @($alternateProperty.Value)) {
            if ($null -eq $alternate) { continue }
            $variants.Add([pscustomobject]@{
                size = [Int64]$alternate.size
                sha256 = ([string]$alternate.sha256).ToLowerInvariant()
            })
        }
    }
    return @($variants)
}

$artifacts = @($config.models) + @($config.auxiliary) + @($config.accelerators)
$results = foreach ($artifact in $artifacts) {
    $relative = if ($artifact.canonical_path) { [string]$artifact.canonical_path } else { [string]$artifact.filename }
    $names = @([IO.Path]::GetFileName($relative)) + @($artifact.aliases)
    $candidates = foreach ($scanRoot in $scanRoots) {
        $canonical = Join-Path $scanRoot $relative
        if (Test-Path -LiteralPath $canonical) { $canonical }
        foreach ($name in $names) {
            Get-ChildItem -LiteralPath $scanRoot -Recurse -File -Filter $name -ErrorAction SilentlyContinue |
                Select-Object -ExpandProperty FullName
        }
    }
    $path = $candidates | Select-Object -Unique | Select-Object -First 1
    $status = 'missing'
    $actualHash = $null
    if ($path) {
        $file = Get-Item -LiteralPath $path
        $acceptedVariants = @(Get-ArtifactVariants $artifact)
        $acceptedForSize = @($acceptedVariants | Where-Object { [Int64]$_.size -eq $file.Length })
        $status = if ($acceptedForSize.Count) { 'size-match' } else { 'size-mismatch' }
        if ($HashAll -or $acceptedForSize.Count) {
            $actualHash = (Get-FileHash -LiteralPath $path -Algorithm SHA256).Hash.ToLowerInvariant()
        }
        if ($acceptedForSize.Count) {
            $acceptedHashes = @($acceptedForSize | ForEach-Object { ([string]$_.sha256).ToLowerInvariant() })
            $status = if ($actualHash -in $acceptedHashes) { 'compatible' } else { 'hash-mismatch' }
        }
    }
    [pscustomobject]@{
        id = $artifact.id
        kind = $artifact.kind
        status = $status
        path = $path
        size = if ($path) { (Get-Item -LiteralPath $path).Length } else { 0 }
        sha256 = $actualHash
    }
}
$results
if ($results.status -contains 'missing' -or
    $results.status -contains 'size-mismatch' -or
    $results.status -contains 'hash-mismatch') {
    exit 2
}
