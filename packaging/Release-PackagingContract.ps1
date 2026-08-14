Set-StrictMode -Version Latest

$ReleasePackagingOwnerSchemaVersion = 1
$ReleaseContentManifestName = "release-content.manifest.json"

function New-UnicodeString {
    param([Parameter(Mandatory = $true)][int[]]$CodePoints)
    return -join @($CodePoints | ForEach-Object { [char]$_ })
}

$ReleasePortableGuideName = New-UnicodeString @(0x4FBF, 0x643A, 0x7248, 0x64CD, 0x4F5C, 0x624B, 0x518C, 0x002E, 0x006D, 0x0064)
$ReleaseModelImportGuideName = New-UnicodeString @(0x6A21, 0x578B, 0x76EE, 0x5F55, 0x4E0E, 0x624B, 0x52A8, 0x5BFC, 0x5165, 0x002E, 0x006D, 0x0064)
$ReleaseDirectoryGuideName = New-UnicodeString @(0x4FBF, 0x643A, 0x7248, 0x76EE, 0x5F55, 0x8BF4, 0x660E, 0x002E, 0x006D, 0x0064)
$ReleasePortableRootDocument = New-UnicodeString @(0x4F7F, 0x7528, 0x8BF4, 0x660E, 0x002D, 0x5148, 0x770B, 0x8FD9, 0x91CC, 0x002E, 0x006D, 0x0064)
$ReleaseUserMaintenanceDirectory = New-UnicodeString @(0x4F7F, 0x7528, 0x4E0E, 0x7EF4, 0x62A4)
$ReleaseComplianceDirectory = New-UnicodeString @(0x53D1, 0x5E03, 0x4E0E, 0x5408, 0x89C4)
$ReleaseQuickStartGuideName = New-UnicodeString @(0x5FEB, 0x901F, 0x5F00, 0x59CB, 0x4E0E, 0x7528, 0x6237, 0x6307, 0x5357, 0x002E, 0x006D, 0x0064)
$ReleaseModelsGuideName = New-UnicodeString @(0x6A21, 0x578B, 0x5B89, 0x88C5, 0x4E0E, 0x6821, 0x9A8C, 0x002E, 0x006D, 0x0064)
$ReleaseDataStorageGuideName = New-UnicodeString @(0x6570, 0x636E, 0x5B58, 0x50A8, 0x5907, 0x4EFD, 0x4E0E, 0x8FC1, 0x79FB, 0x002E, 0x006D, 0x0064)
$ReleaseLicensesGuideName = New-UnicodeString @(0x8BB8, 0x53EF, 0x4E0E, 0x7B2C, 0x4E09, 0x65B9, 0x58F0, 0x660E, 0x002E, 0x006D, 0x0064)
$ReleasePromptAssistantGuideName = New-UnicodeString @(0x63D0, 0x793A, 0x8BCD, 0x52A9, 0x624B, 0x4F7F, 0x7528, 0x6307, 0x5357, 0x002E, 0x006D, 0x0064)
$ReleaseCustomerDocumentMap = [ordered]@{
    "USER-GUIDE.md" = (Join-Path $ReleaseUserMaintenanceDirectory $ReleaseQuickStartGuideName)
    "MODELS.md" = (Join-Path $ReleaseUserMaintenanceDirectory $ReleaseModelsGuideName)
    "DATA-STORAGE.md" = (Join-Path $ReleaseUserMaintenanceDirectory $ReleaseDataStorageGuideName)
    "LICENSES.md" = (Join-Path $ReleaseComplianceDirectory $ReleaseLicensesGuideName)
    "PROMPT-ASSISTANT-ZH-CN.md" = (Join-Path $ReleaseUserMaintenanceDirectory $ReleasePromptAssistantGuideName)
    $ReleasePortableGuideName = (Join-Path $ReleaseUserMaintenanceDirectory $ReleasePortableGuideName)
    $ReleaseModelImportGuideName = (Join-Path $ReleaseUserMaintenanceDirectory $ReleaseModelImportGuideName)
    $ReleaseDirectoryGuideName = (Join-Path $ReleaseUserMaintenanceDirectory $ReleaseDirectoryGuideName)
}
$ReleaseCustomerDocuments = @($ReleaseCustomerDocumentMap.Keys)
$ReleaseTextExtensions = @(
    ".bat", ".cfg", ".cmd", ".conf", ".css", ".csv", ".htm", ".html", ".ini", ".js", ".json",
    ".md", ".mjs", ".ps1", ".pth", ".py", ".pyi", ".rst", ".toml", ".ts", ".tsx", ".txt",
    ".xml", ".yaml", ".yml"
)
# Require a drive-letter boundary so ordinary HTTPS URLs are not mistaken for
# Windows absolute paths because of their protocol prefix.
$ReleaseAbsolutePathPattern = '(?i)(?<![a-z0-9])(?:[a-z]:[\\/]|(?:path\+)?file:///[a-z]:|\\\\[a-z0-9][a-z0-9._-]*\\[^\s\\/:*?"<>|]+)'
$ReleasePackagingContractRepoRoot = [IO.Path]::GetFullPath((Split-Path -Parent $PSScriptRoot))

function Assert-ReleaseDesktopBinaryProvenance {
    param(
        [Parameter(Mandatory = $true)][string]$Path,
        [string[]]$ForbiddenRoots = @()
    )

    if (-not (Test-Path -LiteralPath $Path -PathType Leaf)) {
        throw "Desktop executable is missing: $Path"
    }
    $content = [Text.Encoding]::ASCII.GetString([IO.File]::ReadAllBytes($Path))
    $findings = [Collections.Generic.List[string]]::new()
    foreach ($root in @($ForbiddenRoots | Where-Object { $_ } | Sort-Object -Unique)) {
        $normalized = [IO.Path]::GetFullPath($root).TrimEnd('\', '/')
        if ($content.IndexOf($normalized, [StringComparison]::OrdinalIgnoreCase) -ge 0) {
            $findings.Add($normalized)
        }
    }
    if ($content -match '(?i)(?<![a-z0-9])(?:[a-z]:[\\/][^\x00\r\n]{0,240}?[\\/]\.(?:cargo|rustup)[\\/])') {
        $findings.Add($Matches[0])
    }
    if ($findings.Count) {
        throw "Desktop executable contains build-machine paths: $($findings -join ', ')"
    }
}

function New-ReleaseZipArchive {
    param(
        [Parameter(Mandatory = $true)][string]$SourceDirectory,
        [Parameter(Mandatory = $true)][string]$DestinationPath,
        [Parameter(Mandatory = $true)][string]$RootDirectoryName
    )

    $source = Get-NormalizedPackagingPath $SourceDirectory
    $destination = [IO.Path]::GetFullPath($DestinationPath)
    if (-not (Test-Path -LiteralPath $source -PathType Container)) {
        throw "Release ZIP source directory is missing: $source"
    }
    if ([string]::IsNullOrWhiteSpace($RootDirectoryName) -or
        $RootDirectoryName -in @('.', '..') -or
        $RootDirectoryName.IndexOfAny([IO.Path]::GetInvalidFileNameChars()) -ge 0 -or
        $RootDirectoryName.Contains('/') -or
        $RootDirectoryName.Contains('\')) {
        throw "Release ZIP root must be one safe directory name: $RootDirectoryName"
    }
    if (Test-Path -LiteralPath $destination) {
        throw "Release ZIP destination already exists: $destination"
    }

    New-Item -ItemType Directory -Force -Path (Split-Path -Parent $destination) | Out-Null
    Add-Type -AssemblyName System.IO.Compression
    Add-Type -AssemblyName System.IO.Compression.FileSystem
    $stream = [IO.File]::Open($destination, [IO.FileMode]::CreateNew, [IO.FileAccess]::Write, [IO.FileShare]::None)
    try {
        $archive = [IO.Compression.ZipArchive]::new($stream, [IO.Compression.ZipArchiveMode]::Create, $false)
        try {
            $prefix = $RootDirectoryName.TrimEnd('/', '\')
            [void]$archive.CreateEntry("$prefix/")
            foreach ($directory in Get-ChildItem -LiteralPath $source -Recurse -Directory -Force | Sort-Object FullName) {
                $relative = [Uri]::UnescapeDataString((
                    [Uri]::new($source.TrimEnd('\', '/') + [IO.Path]::DirectorySeparatorChar)
                ).MakeRelativeUri([Uri]::new($directory.FullName)).ToString()).TrimEnd('/')
                [void]$archive.CreateEntry("$prefix/$relative/")
            }
            foreach ($file in Get-ChildItem -LiteralPath $source -Recurse -File -Force | Sort-Object FullName) {
                $relative = [Uri]::UnescapeDataString((
                    [Uri]::new($source.TrimEnd('\', '/') + [IO.Path]::DirectorySeparatorChar)
                ).MakeRelativeUri([Uri]::new($file.FullName)).ToString())
                [IO.Compression.ZipFileExtensions]::CreateEntryFromFile(
                    $archive,
                    $file.FullName,
                    "$prefix/$relative",
                    [IO.Compression.CompressionLevel]::Optimal
                ) | Out-Null
            }
        } finally {
            $archive.Dispose()
        }
    } finally {
        $stream.Dispose()
    }
}

function Assert-ReleaseTextProvenance {
    param(
        [Parameter(Mandatory = $true)][string[]]$Paths,
        [string]$Context = "release text",
        [switch]$AllowThirdPartyAbsolutePaths,
        [string[]]$ForbiddenLiterals = @()
    )

    $findings = [Collections.Generic.List[string]]::new()
    $forbidden = @($ForbiddenLiterals | Where-Object { $_ } | Sort-Object -Unique)
    foreach ($path in @($Paths | Where-Object { $_ })) {
        if (-not (Test-Path -LiteralPath $path -PathType Leaf)) {
            throw "Release text input is missing: $path"
        }
        $content = Get-Content -LiteralPath $path -Raw -Encoding UTF8
        if ($null -eq $content) { $content = "" }
        $rejected = -not $AllowThirdPartyAbsolutePaths -and $content -match $ReleaseAbsolutePathPattern
        if (-not $rejected) {
            foreach ($literal in $forbidden) {
                if ($content.IndexOf($literal, [StringComparison]::OrdinalIgnoreCase) -ge 0) {
                    $rejected = $true
                    break
                }
            }
        }
        if ($rejected) {
            $findings.Add($path)
        }
    }
    if ($findings.Count) {
        throw "$Context contains a forbidden local path or file URL: $($findings -join ', ')"
    }
}

function Get-ReleaseSensitiveRuntimePathLiterals {
    param([Parameter(Mandatory = $true)][string]$PackageRoot)

    $roots = @(
        [Environment]::GetFolderPath([Environment+SpecialFolder]::UserProfile),
        $env:USERPROFILE,
        $ReleasePackagingContractRepoRoot
    )
    $normalizedPackageRoot = [IO.Path]::GetFullPath($PackageRoot).TrimEnd('\', '/')
    if ($normalizedPackageRoot) {
        $roots += $normalizedPackageRoot
    }

    $literals = [Collections.Generic.List[string]]::new()
    foreach ($root in @($roots | Where-Object { $_ } | Sort-Object -Unique)) {
        $normalized = [IO.Path]::GetFullPath($root).TrimEnd('\', '/')
        foreach ($literal in @(
            $normalized,
            $normalized.Replace('\', '/'),
            $normalized.Replace('\', '\\')
        )) {
            if ($literal -and -not $literals.Contains($literal)) {
                $literals.Add($literal)
            }
        }
        try {
            $fileUri = [Uri]::new($normalized).AbsoluteUri
            if ($fileUri -and -not $literals.Contains($fileUri)) {
                $literals.Add($fileUri)
            }
        } catch {
            # The normalized Windows paths above remain authoritative.
        }
    }
    return $literals.ToArray()
}

function Copy-ReleaseCustomerDocuments {
    param(
        [Parameter(Mandatory = $true)][string]$RepoRoot,
        [Parameter(Mandatory = $true)][string]$PackageRoot
    )

    $sourceRoot = Join-Path $RepoRoot "docs"
    $destinationRoot = Join-Path $PackageRoot "docs"
    $sourcePaths = @($ReleaseCustomerDocuments | ForEach-Object { Join-Path $sourceRoot $ReleaseCustomerDocumentMap[$_] })
    $sourcePaths += Join-Path $sourceRoot $ReleaseCustomerDocumentMap["USER-GUIDE.md"]
    Assert-ReleaseTextProvenance -Paths $sourcePaths -Context "Customer documentation"
    New-Item -ItemType Directory -Force -Path $destinationRoot | Out-Null
    foreach ($name in $ReleaseCustomerDocuments) {
        Copy-Item -LiteralPath (Join-Path $sourceRoot $ReleaseCustomerDocumentMap[$name]) -Destination (Join-Path $destinationRoot $name) -Force
    }
    Copy-Item -LiteralPath (Join-Path $sourceRoot $ReleaseCustomerDocumentMap["USER-GUIDE.md"]) -Destination (Join-Path $PackageRoot $ReleasePortableRootDocument) -Force
    $destinationPaths = @($ReleaseCustomerDocuments | ForEach-Object { Join-Path $destinationRoot $_ })
    $destinationPaths += Join-Path $PackageRoot $ReleasePortableRootDocument
    Assert-ReleaseTextProvenance -Paths $destinationPaths -Context "Packaged customer documentation"
}

function Assert-ReleasePackageTextProvenance {
    param([Parameter(Mandatory = $true)][string]$PackageRoot)

    $root = Get-NormalizedPackagingPath $PackageRoot
    $runtimePythonRoot = Join-Path $root "runtime\python"
    $paths = @(
        Get-ChildItem -LiteralPath $root -Recurse -File -Force -ErrorAction SilentlyContinue |
            Where-Object {
                $_.Extension.ToLowerInvariant() -in $ReleaseTextExtensions -or
                $_.Name -in @("METADATA", "WHEEL", "DELVEWHEEL", "RECORD")
            } |
            ForEach-Object { $_.FullName }
    )
    $directUrlFiles = [Collections.Generic.List[string]]::new()
    $strictPaths = [Collections.Generic.List[string]]::new()
    $thirdPartyRuntimePaths = [Collections.Generic.List[string]]::new()
    $strictRuntimeNames = @("requirements-installed.txt", "python311._pth", "pyvenv.cfg")
    foreach ($path in $paths) {
        $name = Split-Path -Leaf $path
        if ($name -ieq "direct_url.json") {
            $directUrlFiles.Add($path)
            continue
        }
        if ((Test-PackagingPathContains -Parent $runtimePythonRoot -Child $path) -and
            $name -notin $strictRuntimeNames) {
            $thirdPartyRuntimePaths.Add($path)
        } else {
            $strictPaths.Add($path)
        }
    }
    if ($directUrlFiles.Count) {
        throw "Release Python runtime contains local-install provenance: $($directUrlFiles -join ', ')"
    }

    if ($strictPaths.Count) {
        Assert-ReleaseTextProvenance -Paths $strictPaths.ToArray() -Context "First-party release package text"
    }
    if ($thirdPartyRuntimePaths.Count) {
        Assert-ReleaseTextProvenance `
            -Paths $thirdPartyRuntimePaths.ToArray() `
            -Context "Third-party Python runtime text" `
            -AllowThirdPartyAbsolutePaths `
            -ForbiddenLiterals (Get-ReleaseSensitiveRuntimePathLiterals -PackageRoot $root)
    }
}

function Get-NormalizedPackagingPath {
    param([Parameter(Mandatory = $true)][string]$Path)

    return [IO.Path]::GetFullPath($Path).TrimEnd([IO.Path]::DirectorySeparatorChar, [IO.Path]::AltDirectorySeparatorChar)
}

function Test-PackagingPathContains {
    param(
        [Parameter(Mandatory = $true)][string]$Parent,
        [Parameter(Mandatory = $true)][string]$Child
    )

    $normalizedParent = (Get-NormalizedPackagingPath $Parent) + [IO.Path]::DirectorySeparatorChar
    $normalizedChild = Get-NormalizedPackagingPath $Child
    return $normalizedChild.StartsWith($normalizedParent, [StringComparison]::OrdinalIgnoreCase)
}

function Assert-PackagingPathsDoNotOverlap {
    param(
        [Parameter(Mandatory = $true)][string]$First,
        [Parameter(Mandatory = $true)][string]$Second,
        [string]$Description = "Packaging paths"
    )

    $firstPath = Get-NormalizedPackagingPath $First
    $secondPath = Get-NormalizedPackagingPath $Second
    if ($firstPath -eq $secondPath -or
        (Test-PackagingPathContains -Parent $firstPath -Child $secondPath) -or
        (Test-PackagingPathContains -Parent $secondPath -Child $firstPath)) {
        throw "$Description must not overlap: $firstPath; $secondPath"
    }
}

function Assert-SafePackagingDirectory {
    param(
        [Parameter(Mandatory = $true)][string]$Directory,
        [string[]]$ProtectedPaths = @()
    )

    $normalized = Get-NormalizedPackagingPath $Directory
    $root = [IO.Path]::GetPathRoot($normalized).TrimEnd('\', '/')
    if (-not $root -or $normalized.TrimEnd('\', '/') -eq $root) {
        throw "Refusing to use a filesystem root as a packaging work directory: $normalized"
    }
    if ((Split-Path -Leaf $normalized).Length -lt 3) {
        throw "Refusing to use an unsafe packaging work directory: $normalized"
    }
    foreach ($protected in @($ProtectedPaths | Where-Object { $_ })) {
        $protectedPath = Get-NormalizedPackagingPath $protected
        if ($normalized -eq $protectedPath -or
            (Test-PackagingPathContains -Parent $normalized -Child $protectedPath)) {
            throw "Packaging work directory is protected: $normalized"
        }
    }

    $cursor = $normalized
    while ($cursor) {
        if (Test-Path -LiteralPath $cursor) {
            $item = Get-Item -LiteralPath $cursor -Force
            if (($item.Attributes -band [IO.FileAttributes]::ReparsePoint) -ne 0) {
                throw "Packaging work directory traverses a reparse point: $cursor"
            }
        }
        $parent = Split-Path -Parent $cursor
        if (-not $parent -or $parent -eq $cursor) { break }
        $cursor = $parent
    }
    return $normalized
}

function Get-PackagingOwnerMarkerPath {
    param([Parameter(Mandatory = $true)][string]$Directory)

    return (Get-NormalizedPackagingPath $Directory) + ".h3-packaging-owner.json"
}

function Assert-PackagingOwnerMarker {
    param(
        [Parameter(Mandatory = $true)][string]$Directory,
        [Parameter(Mandatory = $true)][string]$Kind,
        [Parameter(Mandatory = $true)][string]$RepoRoot
    )

    $normalized = Get-NormalizedPackagingPath $Directory
    $markerPath = Get-PackagingOwnerMarkerPath $normalized
    if (-not (Test-Path -LiteralPath $markerPath -PathType Leaf)) {
        throw "Refusing to remove an unowned packaging directory: $normalized"
    }
    $markerItem = Get-Item -LiteralPath $markerPath -Force
    if (($markerItem.Attributes -band [IO.FileAttributes]::ReparsePoint) -ne 0) {
        throw "Packaging ownership marker must not be a reparse point: $markerPath"
    }
    try {
        $marker = Get-Content -LiteralPath $markerPath -Raw -Encoding UTF8 | ConvertFrom-Json
    } catch {
        throw "Packaging ownership marker is unreadable: $markerPath"
    }
    if ([int]$marker.schemaVersion -ne $ReleasePackagingOwnerSchemaVersion -or
        [string]$marker.kind -ne $Kind -or
        (Get-NormalizedPackagingPath ([string]$marker.path)) -ne $normalized -or
        (Get-NormalizedPackagingPath ([string]$marker.repoRoot)) -ne (Get-NormalizedPackagingPath $RepoRoot)) {
        throw "Packaging ownership marker does not match the requested directory: $markerPath"
    }
    return $markerPath
}

function Initialize-PackagingOwnedDirectory {
    param(
        [Parameter(Mandatory = $true)][string]$Directory,
        [Parameter(Mandatory = $true)][string]$Kind,
        [Parameter(Mandatory = $true)][string]$RepoRoot,
        [string[]]$ProtectedPaths = @(),
        [switch]$Force
    )

    $normalized = Assert-SafePackagingDirectory -Directory $Directory -ProtectedPaths $ProtectedPaths
    $markerPath = Get-PackagingOwnerMarkerPath $normalized
    if (Test-Path -LiteralPath $normalized) {
        if (-not $Force) {
            throw "Packaging work directory already exists: $normalized. Use -Force only for a directory created by this script."
        }
        Assert-PackagingOwnerMarker -Directory $normalized -Kind $Kind -RepoRoot $RepoRoot | Out-Null
        Remove-Item -LiteralPath $normalized -Recurse -Force
    } elseif (Test-Path -LiteralPath $markerPath) {
        if (-not $Force) {
            throw "A stale packaging ownership marker exists: $markerPath"
        }
        Assert-PackagingOwnerMarker -Directory $normalized -Kind $Kind -RepoRoot $RepoRoot | Out-Null
        Remove-Item -LiteralPath $markerPath -Force
    }

    New-Item -ItemType Directory -Force -Path $normalized | Out-Null
    $marker = [ordered]@{
        schemaVersion = $ReleasePackagingOwnerSchemaVersion
        kind = $Kind
        path = $normalized
        repoRoot = Get-NormalizedPackagingPath $RepoRoot
        createdUtc = [DateTime]::UtcNow.ToString("o")
    }
    $marker | ConvertTo-Json -Depth 3 | Set-Content -LiteralPath $markerPath -Encoding UTF8
    return $normalized
}

function Remove-PackagingOwnedDirectory {
    param(
        [Parameter(Mandatory = $true)][string]$Directory,
        [Parameter(Mandatory = $true)][string]$Kind,
        [Parameter(Mandatory = $true)][string]$RepoRoot
    )

    $normalized = Assert-SafePackagingDirectory -Directory $Directory -ProtectedPaths @($RepoRoot)
    $markerPath = Assert-PackagingOwnerMarker -Directory $normalized -Kind $Kind -RepoRoot $RepoRoot
    if (Test-Path -LiteralPath $normalized) {
        Remove-Item -LiteralPath $normalized -Recurse -Force
    }
    Remove-Item -LiteralPath $markerPath -Force
}

function Assert-PackagingOutputSetAvailable {
    param(
        [Parameter(Mandatory = $true)][string]$OutputDirectory,
        [Parameter(Mandatory = $true)][string[]]$ArtifactPaths,
        [switch]$Force
    )

    $outputRoot = Get-NormalizedPackagingPath $OutputDirectory
    foreach ($artifact in $ArtifactPaths) {
        $artifactPath = Get-NormalizedPackagingPath $artifact
        if ((Split-Path -Parent $artifactPath) -ne $outputRoot) {
            throw "Packaging output must be a direct child of its output directory: $artifactPath"
        }
        if ((Test-Path -LiteralPath $artifactPath) -and
            -not (Test-Path -LiteralPath $artifactPath -PathType Leaf)) {
            throw "Packaging output path is not a replaceable file: $artifactPath"
        }
    }
    $existing = @($ArtifactPaths | Where-Object { Test-Path -LiteralPath $_ })
    if ($existing.Count -and -not $Force) {
        throw "Packaging output already exists. Use -Force to replace the complete output set: $($existing -join ', ')"
    }
}

function Remove-PackagingOutputSet {
    param(
        [Parameter(Mandatory = $true)][string]$OutputDirectory,
        [Parameter(Mandatory = $true)][string[]]$ArtifactPaths,
        [switch]$Force
    )

    Assert-PackagingOutputSetAvailable -OutputDirectory $OutputDirectory -ArtifactPaths $ArtifactPaths -Force:$Force
    if (-not $Force) { return }
    foreach ($artifact in $ArtifactPaths) {
        if (Test-Path -LiteralPath $artifact -PathType Leaf) {
            Remove-Item -LiteralPath $artifact -Force
        } elseif (Test-Path -LiteralPath $artifact) {
            throw "Packaging output path is not a file: $artifact"
        }
    }
}

function Get-ReleaseContentContract {
    param([Parameter(Mandatory = $true)][string]$ManifestPath)

    if (-not (Test-Path -LiteralPath $ManifestPath -PathType Leaf)) {
        throw "Release content manifest is missing: $ManifestPath"
    }
    $contract = Get-Content -LiteralPath $ManifestPath -Raw -Encoding UTF8 | ConvertFrom-Json
    if ([int]$contract.schemaVersion -ne 1 -or @($contract.allowedRuntimeAssets).Count -eq 0) {
        throw "Release content manifest is invalid: $ManifestPath"
    }
    return $contract
}

function Get-NormalizedPackageRelativePath {
    param([Parameter(Mandatory = $true)][string]$Path)

    return $Path.Replace('\', '/').TrimStart('/').ToLowerInvariant()
}

function Get-AllowedRuntimeAssetRecord {
    param(
        [Parameter(Mandatory = $true)][object]$Contract,
        [Parameter(Mandatory = $true)][string]$RelativePath
    )

    $normalized = Get-NormalizedPackageRelativePath $RelativePath
    return @($Contract.allowedRuntimeAssets | Where-Object {
        (Get-NormalizedPackageRelativePath ([string]$_.path)) -eq $normalized
    }) | Select-Object -First 1
}

function Assert-AllowedRuntimeAsset {
    param(
        [Parameter(Mandatory = $true)][object]$Record,
        [Parameter(Mandatory = $true)][string]$Path
    )

    if (-not (Test-Path -LiteralPath $Path -PathType Leaf)) {
        throw "Required packaged runtime asset is missing: $Path"
    }
    $file = Get-Item -LiteralPath $Path
    $hash = (Get-FileHash -LiteralPath $Path -Algorithm SHA256).Hash.ToLowerInvariant()
    if ([Int64]$file.Length -ne [Int64]$Record.bytes -or $hash -ne ([string]$Record.sha256).ToLowerInvariant()) {
        throw "Packaged runtime asset failed its size/SHA256 contract: $Path"
    }
}

function Copy-AllowedRuntimeAssets {
    param(
        [Parameter(Mandatory = $true)][string]$RepoRoot,
        [Parameter(Mandatory = $true)][string]$PackageRoot,
        [Parameter(Mandatory = $true)][string]$ManifestPath
    )

    $contract = Get-ReleaseContentContract -ManifestPath $ManifestPath
    foreach ($record in @($contract.allowedRuntimeAssets)) {
        $relative = ([string]$record.path).Replace('/', '\')
        $source = Join-Path $RepoRoot $relative
        Assert-AllowedRuntimeAsset -Record $record -Path $source
        $destination = Join-Path $PackageRoot $relative
        New-Item -ItemType Directory -Force -Path (Split-Path -Parent $destination) | Out-Null
        Copy-Item -LiteralPath $source -Destination $destination -Force
        Assert-AllowedRuntimeAsset -Record $record -Path $destination
    }
}

function Test-IsReleaseWeightCandidate {
    param(
        [Parameter(Mandatory = $true)][object]$Contract,
        [Parameter(Mandatory = $true)][string]$RelativePath,
        [Parameter(Mandatory = $true)][IO.FileInfo]$File
    )

    $normalized = Get-NormalizedPackageRelativePath $RelativePath
    if ($normalized -like "data/models/*") {
        return $true
    }
    $extension = $File.Extension.ToLowerInvariant()
    $inPythonRuntime = $normalized -like "runtime/python/*"
    if ($extension -in @($Contract.alwaysForbiddenWeightExtensions | ForEach-Object { ([string]$_).ToLowerInvariant() })) {
        return $true
    }
    if ($extension -notin @($Contract.genericWeightExtensions | ForEach-Object { ([string]$_).ToLowerInvariant() })) {
        return $false
    }
    if (-not $inPythonRuntime) { return $true }
    if ([Int64]$File.Length -gt [Int64]$Contract.genericWeightSizeThreshold) { return $true }
    $modelDirectoryPattern = '(^|/)(models?|checkpoints?|diffusion_models|text_encoders?|vae|loras?|controlnet|unet)(/|$)'
    return $normalized -match $modelDirectoryPattern
}

function Assert-ReleaseContentPolicy {
    param(
        [Parameter(Mandatory = $true)][string]$PackageRoot,
        [Parameter(Mandatory = $true)][string]$ManifestPath
    )

    $packagePath = Get-NormalizedPackagingPath $PackageRoot
    $contract = Get-ReleaseContentContract -ManifestPath $ManifestPath
    $allowedPaths = @{}
    foreach ($record in @($contract.allowedRuntimeAssets)) {
        $relative = Get-NormalizedPackageRelativePath ([string]$record.path)
        $path = Join-Path $packagePath $relative.Replace('/', '\')
        Assert-AllowedRuntimeAsset -Record $record -Path $path
        $allowedPaths[$relative] = $true
    }

    $findings = [Collections.Generic.List[string]]::new()
    foreach ($file in Get-ChildItem -LiteralPath $packagePath -Recurse -File -Force) {
        $relative = [Uri]::UnescapeDataString((
            [Uri]::new($packagePath.TrimEnd('\', '/') + [IO.Path]::DirectorySeparatorChar)
        ).MakeRelativeUri([Uri]::new($file.FullName)).ToString()).Replace('\', '/')
        $normalized = Get-NormalizedPackageRelativePath $relative
        if ($allowedPaths.ContainsKey($normalized)) { continue }
        if (Test-IsReleaseWeightCandidate -Contract $contract -RelativePath $normalized -File $file) {
            $findings.Add($file.FullName)
        }
    }
    if ($findings.Count) {
        throw "Release application package contains model weights: $($findings -join ', ')"
    }
}
