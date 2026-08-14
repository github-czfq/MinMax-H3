[CmdletBinding(SupportsShouldProcess)]
param(
    [string]$RepoRoot = (Split-Path -Parent $PSScriptRoot),
    [string]$LogPath = ""
)

$ErrorActionPreference = "Stop"
$identity = [Security.Principal.WindowsIdentity]::GetCurrent()
$principal = [Security.Principal.WindowsPrincipal]::new($identity)
if (-not $principal.IsInRole([Security.Principal.WindowsBuiltInRole]::Administrator)) {
    throw "This cleanup requires an elevated Administrator PowerShell session."
}

$repo = [IO.Path]::GetFullPath($RepoRoot).TrimEnd([char]92)
$portable = [IO.Path]::GetFullPath((Join-Path $repo "H3 minmax")).TrimEnd([char]92)
$LogPath = if ($LogPath) { $LogPath } else { Join-Path $repo "docs\reports\cleanup-historical-artifacts.log" }
$log = [IO.Path]::GetFullPath($LogPath)
if (-not $log.StartsWith($repo + [char]92, [StringComparison]::OrdinalIgnoreCase)) {
    throw "Log path must remain inside the repository."
}
[IO.Directory]::CreateDirectory((Split-Path -Parent $log)) | Out-Null

$allowList = @(
    (Join-Path $repo "dist"),
    (Join-Path $repo "H3 minmax.zip"),
    (Join-Path $repo "H3-Studio.dev-build.backup.exe"),
    (Join-Path $repo "H3-Studio.exe"),
    (Join-Path $repo "H3-Studio.pre-t8.exe"),
    (Join-Path $repo "H3-Studio.prev.exe"),
    (Join-Path $repo "H3-Studio.updated.exe"),
    (Join-Path ([IO.Path]::GetPathRoot($repo)) "H3-release-build"),
    (Join-Path ([IO.Path]::GetPathRoot($repo)) "H3-private-backup")
) | ForEach-Object { [IO.Path]::GetFullPath($_).TrimEnd([char]92) }

function Assert-AllowedPath([string]$Path) {
    $full = [IO.Path]::GetFullPath($Path).TrimEnd([char]92)
    if ($full -eq $portable -or $full.StartsWith($portable + [char]92, [StringComparison]::OrdinalIgnoreCase)) {
        throw "Refusing to remove the active portable package: $full"
    }
    if (-not ($allowList -contains $full)) {
        throw "Path is not in the historical-artifact allow list: $full"
    }
    return $full
}

function Remove-HistoricalPath([string]$Path) {
    $full = Assert-AllowedPath $Path
    if (-not (Test-Path -LiteralPath $full)) {
        return [pscustomobject]@{ Path = $full; Status = "absent" }
    }
    if (-not $PSCmdlet.ShouldProcess($full, "Delete historical H3 artifact")) {
        return [pscustomobject]@{ Path = $full; Status = "skipped" }
    }

    try {
        Remove-Item -LiteralPath $full -Recurse -Force
    }
    catch {
        & takeown.exe /F $full /R /D Y | Out-Null
        & icacls.exe $full /grant "${env:USERNAME}:(OI)(CI)F" /T /C /Q | Out-Null
        Remove-Item -LiteralPath $full -Recurse -Force
    }
    return [pscustomobject]@{ Path = $full; Status = "deleted" }
}

$results = foreach ($target in $allowList) {
    try {
        Remove-HistoricalPath $target
    }
    catch {
        [pscustomobject]@{
            Path = $target
            Status = "failed"
            Error = $_.Exception.Message
        }
    }
}

$results | ConvertTo-Json -Depth 4 | Set-Content -LiteralPath $log -Encoding UTF8
$failed = @($results | Where-Object Status -eq "failed")
Write-Output "Cleanup log: $log"
Write-Output "Deleted: $(@($results | Where-Object Status -eq 'deleted').Count)"
Write-Output "Failed: $($failed.Count)"
if ($failed.Count) {
    exit 1
}
