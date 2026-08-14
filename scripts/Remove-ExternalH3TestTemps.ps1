[CmdletBinding()]
param(
    [string]$DriveRoot = ([IO.Path]::GetPathRoot((Split-Path -Parent $PSScriptRoot))),
    [string]$LogPath = ""
)

$ErrorActionPreference = "Stop"
$identity = [Security.Principal.WindowsIdentity]::GetCurrent()
$principal = [Security.Principal.WindowsPrincipal]::new($identity)
if (-not $principal.IsInRole([Security.Principal.WindowsBuiltInRole]::Administrator)) {
    throw "This cleanup requires an elevated Administrator PowerShell session."
}

$drive = [IO.Path]::GetFullPath($DriveRoot)
if ([IO.Path]::GetPathRoot($drive) -ne $drive) {
    throw "DriveRoot must be a filesystem root."
}

$workspace = [IO.Path]::GetFullPath((Split-Path -Parent $PSScriptRoot)).TrimEnd([char]92)
$LogPath = if ($LogPath) { $LogPath } else { Join-Path $workspace "docs\reports\cleanup-external-h3-test-temp.log" }
$log = [IO.Path]::GetFullPath($LogPath)
if (-not $log.StartsWith($workspace + [char]92, [StringComparison]::OrdinalIgnoreCase)) {
    throw "Log path must remain inside the workspace."
}
[IO.Directory]::CreateDirectory((Split-Path -Parent $log)) | Out-Null

$targets = Get-ChildItem -LiteralPath $drive -Directory -Force -Filter "H3-test-temp*" |
    Where-Object { $_.Parent.FullName -eq $drive }

$results = foreach ($target in $targets) {
    $full = [IO.Path]::GetFullPath($target.FullName).TrimEnd([char]92)
    $expectedPrefix = $drive.TrimEnd([char]92) + "\H3-test-temp"
    if (-not $full.StartsWith($expectedPrefix, [StringComparison]::OrdinalIgnoreCase)) {
        [pscustomobject]@{ Path = $full; Status = "rejected" }
        continue
    }

    try {
        & takeown.exe /F $full /R /D Y | Out-Null
        & icacls.exe $full /grant "${env:USERNAME}:(OI)(CI)F" /T /C /Q | Out-Null
        Remove-Item -LiteralPath $full -Recurse -Force
        [pscustomobject]@{ Path = $full; Status = "deleted" }
    }
    catch {
        [pscustomobject]@{
            Path = $full
            Status = "failed"
            Error = $_.Exception.Message
        }
    }
}

$results | Format-Table -AutoSize | Out-String | Set-Content -LiteralPath $log -Encoding UTF8
$failed = @($results | Where-Object Status -eq "failed")
Write-Output "Cleanup log: $log"
Write-Output "Deleted: $(@($results | Where-Object Status -eq 'deleted').Count)"
Write-Output "Failed: $($failed.Count)"
if ($failed.Count) {
    exit 1
}
