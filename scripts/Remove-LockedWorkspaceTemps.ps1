[CmdletBinding()]
param(
    [string]$RepoRoot = (Split-Path -Parent $PSScriptRoot),
    [string]$LogPath = ""
)

$ErrorActionPreference = "Stop"
$repo = [IO.Path]::GetFullPath($RepoRoot).TrimEnd([char]92)
$identity = [Security.Principal.WindowsIdentity]::GetCurrent()
$principal = [Security.Principal.WindowsPrincipal]::new($identity)
$isAdmin = $principal.IsInRole([Security.Principal.WindowsBuiltInRole]::Administrator)
if (-not $isAdmin) {
    throw "This cleanup requires an elevated Administrator PowerShell session."
}

if (-not $LogPath) {
    $LogPath = Join-Path $repo "docs\reports\cleanup-elevated.log"
}
$log = [IO.Path]::GetFullPath($LogPath)
if (-not $log.StartsWith($repo + [char]92, [StringComparison]::OrdinalIgnoreCase)) {
    throw "Log path must remain inside the repository."
}
[IO.Directory]::CreateDirectory((Split-Path -Parent $log)) | Out-Null

function Assert-WorkspacePath([string]$Path) {
    $full = [IO.Path]::GetFullPath($Path).TrimEnd([char]92)
    if ($full -eq $repo -or -not $full.StartsWith($repo + [char]92, [StringComparison]::OrdinalIgnoreCase)) {
        throw "Refusing to operate outside the workspace: $full"
    }
    return $full
}

function Remove-LockedPath([string]$Path) {
    $full = Assert-WorkspacePath $Path
    if (-not (Test-Path -LiteralPath $full)) {
        return [pscustomobject]@{ Path = $full; Status = "absent" }
    }

    & takeown.exe /F $full /R /D Y | Out-Null
    & icacls.exe $full /grant "${env:USERNAME}:(OI)(CI)F" /T /C /Q | Out-Null
    Remove-Item -LiteralPath $full -Recurse -Force
    return [pscustomobject]@{ Path = $full; Status = "deleted" }
}

$targets = @(
    Get-ChildItem -LiteralPath $repo -Directory -Force -Filter ".pytest-tmp-*" |
        ForEach-Object { $_.FullName }
)
$targets += @(
    (Join-Path $repo ".pytest_cache"),
    (Join-Path $repo "archive\locked-generated"),
    (Join-Path $repo "archive\locked-test-temp")
)

$results = foreach ($target in $targets) {
    try {
        Remove-LockedPath $target
    }
    catch {
        [pscustomobject]@{
            Path = $target
            Status = "failed"
            Error = $_.Exception.Message
        }
    }
}

$results | Format-Table -AutoSize | Out-String | Set-Content -LiteralPath $log -Encoding UTF8
$failed = @($results | Where-Object Status -eq "failed")
if (-not $failed.Count) {
    $archive = Join-Path $repo "archive"
    if ((Test-Path -LiteralPath $archive) -and -not (Get-ChildItem -LiteralPath $archive -Force)) {
        Remove-Item -LiteralPath $archive -Force
    }
}

Write-Output "Cleanup log: $log"
Write-Output "Deleted: $(@($results | Where-Object Status -eq 'deleted').Count)"
Write-Output "Failed: $($failed.Count)"
if ($failed.Count) {
    exit 1
}
