[CmdletBinding()]
param(
    [string]$LauncherPath,
    [string]$TemporaryRoot = (Join-Path ([IO.Path]::GetTempPath()) "h3-launcher-test"),
    [switch]$KeepTemporaryFiles
)

Set-StrictMode -Version Latest
$ErrorActionPreference = "Stop"
$ScriptRoot = Split-Path -Parent $MyInvocation.MyCommand.Path
if (-not $LauncherPath) { $LauncherPath = Join-Path $ScriptRoot "Start-H3-Studio.ps1" }
$LauncherPath = [IO.Path]::GetFullPath($LauncherPath)
if (-not (Test-Path -LiteralPath $LauncherPath -PathType Leaf)) {
    throw "Portable launcher is missing: $LauncherPath"
}

function Assert-Condition {
    param([bool]$Condition, [string]$Message)
    if (-not $Condition) { throw $Message }
}

function Read-CapturedText {
    param([string[]]$Paths)
    $parts = foreach ($path in $Paths) {
        if (Test-Path -LiteralPath $path -PathType Leaf) {
            Get-Content -LiteralPath $path -Raw -Encoding UTF8 -ErrorAction SilentlyContinue
        }
    }
    return ($parts -join "`n")
}

$testRoot = Join-Path ([IO.Path]::GetFullPath($TemporaryRoot)) ("portable-launcher-" + [Guid]::NewGuid().ToString("N"))
$packageRoot = Join-Path $testRoot "H3 minmax"
$launcherStdout = Join-Path $testRoot "launcher.stdout.log"
$launcherStderr = Join-Path $testRoot "launcher.stderr.log"
$secondLauncherStdout = Join-Path $testRoot "second-launcher.stdout.log"
$secondLauncherStderr = Join-Path $testRoot "second-launcher.stderr.log"
$fakePidPath = Join-Path $packageRoot "data\fake-desktop.pid"
$launcherProcess = $null
$secondLauncherProcess = $null
$fakeDesktopPid = $null

try {
    foreach ($directory in @(
        $packageRoot,
        (Join-Path $packageRoot "config"),
        (Join-Path $packageRoot "runtime\python"),
        (Join-Path $packageRoot "tools\ffmpeg"),
        (Join-Path $packageRoot "data\logs"),
        (Join-Path $packageRoot "outputs")
    )) {
        New-Item -ItemType Directory -Force -Path $directory | Out-Null
    }

    Copy-Item -LiteralPath $LauncherPath -Destination (Join-Path $packageRoot "Start-H3-Studio.ps1") -Force
    Set-Content -LiteralPath (Join-Path $packageRoot "runtime\python\python.exe") -Value "test" -Encoding ASCII
    Set-Content -LiteralPath (Join-Path $packageRoot "tools\ffmpeg\ffmpeg.exe") -Value "test" -Encoding ASCII
    Set-Content -LiteralPath (Join-Path $packageRoot "tools\ffmpeg\ffprobe.exe") -Value "test" -Encoding ASCII
    Set-Content -LiteralPath (Join-Path $packageRoot "prompt-template.md") -Value "test" -Encoding UTF8

    $configuration = [ordered]@{
        dataDirectory = "data"
        libraryDirectory = "outputs"
        promptTemplate = "prompt-template.md"
        externalModelRoots = @()
        runtime = [ordered]@{
            python = "runtime/python/python.exe"
            ffmpegDirectory = "tools/ffmpeg"
        }
    }
    $configuration | ConvertTo-Json -Depth 5 | Set-Content -LiteralPath (Join-Path $packageRoot "config\portable.json") -Encoding UTF8

    $backendStdout = Join-Path $packageRoot "data\logs\backend.stdout.log"
    $backendStderr = Join-Path $packageRoot "data\logs\backend.stderr.log"
    Set-Content -LiteralPath $backendStdout -Value "STALE stdout must not replay" -Encoding UTF8
    Set-Content -LiteralPath $backendStderr -Value "STALE stderr must not replay" -Encoding UTF8

    $fakeDesktopSource = @'
using System;
using System.Diagnostics;
using System.IO;
using System.Text;
using System.Threading;

public static class PortableLauncherFakeDesktop
{
    public static int Main()
    {
        string data = Environment.GetEnvironmentVariable("H3_STUDIO_DATA_DIR");
        if (String.IsNullOrWhiteSpace(data)) return 90;

        Directory.CreateDirectory(data);
        File.WriteAllText(Path.Combine(data, "fake-desktop.pid"), Process.GetCurrentProcess().Id.ToString());
        Thread.Sleep(700);

        string logs = Path.Combine(data, "logs");
        Directory.CreateDirectory(logs);
        var utf8 = new UTF8Encoding(false);
        string unbuffered = Environment.GetEnvironmentVariable("PYTHONUNBUFFERED") ?? "<missing>";
        string portableLaunched = Environment.GetEnvironmentVariable("H3_STUDIO_PORTABLE_LAUNCHED") ?? "<missing>";
        string launcherPid = Environment.GetEnvironmentVariable("H3_STUDIO_LAUNCHER_PID") ?? "<missing>";
        string launcherStarted = Environment.GetEnvironmentVariable("H3_STUDIO_LAUNCHER_STARTED_FILETIME") ?? "<missing>";
        File.WriteAllText(
            Path.Combine(logs, "backend.stdout.log"),
            "CURRENT stdout ready\n" +
            "CURRENT env PYTHONUNBUFFERED=" + unbuffered + "\n" +
            "CURRENT env H3_STUDIO_PORTABLE_LAUNCHED=" + portableLaunched + "\n" +
            "CURRENT env H3_STUDIO_LAUNCHER_PID=" + launcherPid + "\n" +
            "CURRENT env H3_STUDIO_LAUNCHER_STARTED_FILETIME=" + launcherStarted + "\n" +
            "CURRENT token=abcdefghijklmnopqrstuvwxyz0123456789\n" +
            "CURRENT api_key=APIKEYabcdefghijklmnopqrstuvwxyz0123456789\n",
            utf8
        );
        File.WriteAllText(
            Path.Combine(logs, "backend.stderr.log"),
            "CURRENT stderr ready\n" +
            "CURRENT Authorization: Bearer bearerabcdefghijklmnopqrstuvwxyz0123456789\n",
            utf8
        );

        // Keep the desktop alive so the test can prove log forwarding is live.
        Thread.Sleep(2200);
        long parsedPid;
        long parsedStarted;
        bool launcherIdentityPresent = Int64.TryParse(launcherPid, out parsedPid) && parsedPid > 0 &&
            Int64.TryParse(launcherStarted, out parsedStarted) && parsedStarted > 0;
        return unbuffered == "1" && portableLaunched == "1" && launcherIdentityPresent ? 37 : 91;
    }
}
'@
    $fakeDesktopPath = Join-Path $packageRoot "H3-Studio.exe"
    Add-Type -TypeDefinition $fakeDesktopSource -Language CSharp -OutputAssembly $fakeDesktopPath -OutputType ConsoleApplication

    $powershell = Join-Path $PSHOME "powershell.exe"
    $launcherUnderTest = Join-Path $packageRoot "Start-H3-Studio.ps1"
    $processInfo = [Diagnostics.ProcessStartInfo]::new()
    $processInfo.FileName = Join-Path $env:SystemRoot "System32\cmd.exe"
    $processInfo.Arguments = "/d /s /c `"`"$powershell`" -NoLogo -NoProfile -ExecutionPolicy Bypass -File `"$launcherUnderTest`" 1>`"$launcherStdout`" 2>`"$launcherStderr`"`""
    $processInfo.UseShellExecute = $false
    $launcherProcess = [Diagnostics.Process]::Start($processInfo)

    $deadline = [DateTime]::UtcNow.AddSeconds(10)
    $liveForwardingObserved = $false
    do {
        Start-Sleep -Milliseconds 100
        $launcherProcess.Refresh()
        $captured = Read-CapturedText @($launcherStdout, $launcherStderr)
        if ($captured -match 'CURRENT stdout ready' -and $captured -match 'CURRENT stderr ready') {
            $liveForwardingObserved = -not $launcherProcess.HasExited
            break
        }
    } while ([DateTime]::UtcNow -lt $deadline -and -not $launcherProcess.HasExited)

    Assert-Condition $liveForwardingObserved "Portable launcher did not forward current stdout/stderr while the desktop was still running."

    $secondProcessInfo = [Diagnostics.ProcessStartInfo]::new()
    $secondProcessInfo.FileName = Join-Path $env:SystemRoot "System32\cmd.exe"
    $secondProcessInfo.Arguments = "/d /s /c `"`"$powershell`" -NoLogo -NoProfile -ExecutionPolicy Bypass -File `"$launcherUnderTest`" 1>`"$secondLauncherStdout`" 2>`"$secondLauncherStderr`"`""
    $secondProcessInfo.UseShellExecute = $false
    $secondLauncherProcess = [Diagnostics.Process]::Start($secondProcessInfo)
    Assert-Condition ($secondLauncherProcess.WaitForExit(5000)) "A second portable launcher did not reject a concurrent instance."
    $secondLauncherProcess.WaitForExit()
    $secondCaptured = Read-CapturedText @($secondLauncherStdout, $secondLauncherStderr)
    Assert-Condition ($secondLauncherProcess.ExitCode -eq 2) "A second portable launcher did not return the already-running exit code 2."
    Assert-Condition ($secondCaptured -match 'already running') "A second portable launcher did not explain that the application is already running."

    Assert-Condition ($launcherProcess.WaitForExit(10000)) "Portable launcher did not exit after the fake desktop completed."
    $launcherProcess.WaitForExit()
    $captured = Read-CapturedText @($launcherStdout, $launcherStderr)

    $launcherExitCode = $launcherProcess.ExitCode
    Assert-Condition ($launcherExitCode -eq 37) "Portable launcher did not pass through desktop exit code 37 (actual: $launcherExitCode)."
    Assert-Condition ($captured -notmatch 'STALE stdout must not replay') "Portable launcher replayed stale backend stdout."
    Assert-Condition ($captured -notmatch 'STALE stderr must not replay') "Portable launcher replayed stale backend stderr."
    Assert-Condition ($captured -match 'CURRENT stdout ready') "Portable launcher did not forward current backend stdout."
    Assert-Condition ($captured -match 'CURRENT stderr ready') "Portable launcher did not forward current backend stderr."
    Assert-Condition ($captured -match 'CURRENT env PYTHONUNBUFFERED=1') "Portable launcher did not set PYTHONUNBUFFERED=1 for the desktop process."
    Assert-Condition ($captured -match 'CURRENT env H3_STUDIO_PORTABLE_LAUNCHED=1') "Portable launcher did not mark the inner desktop process and would recurse when H3-Studio.exe is opened directly."
    Assert-Condition ($captured -match 'CURRENT env H3_STUDIO_LAUNCHER_PID=\d+') "Portable launcher did not identify its process for desktop lifetime supervision."
    Assert-Condition ($captured -match 'CURRENT env H3_STUDIO_LAUNCHER_STARTED_FILETIME=\d+') "Portable launcher did not provide a stable process start time for desktop lifetime supervision."
    foreach ($secret in @(
        "abcdefghijklmnopqrstuvwxyz0123456789",
        "APIKEYabcdefghijklmnopqrstuvwxyz0123456789",
        "bearerabcdefghijklmnopqrstuvwxyz0123456789"
    )) {
        Assert-Condition (-not $captured.Contains($secret)) "Portable launcher exposed a token, Bearer credential, or api_key value."
    }
    Assert-Condition ($captured -match '<redacted>') "Portable launcher did not emit a visible redaction marker."

    Assert-Condition (Test-Path -LiteralPath $fakePidPath -PathType Leaf) "Fake desktop did not record its process ID."
    $fakeDesktopPid = [int](Get-Content -LiteralPath $fakePidPath -Raw -Encoding ASCII)
    Start-Sleep -Milliseconds 200
    Assert-Condition (-not (Get-Process -Id $fakeDesktopPid -ErrorAction SilentlyContinue)) "Portable launcher left the fake desktop process running."
    Assert-Condition (-not (Get-Process -Id $launcherProcess.Id -ErrorAction SilentlyContinue)) "Portable launcher PowerShell process remained running after exit."

    Write-Host "Portable launcher behavior passed."
} finally {
    if ($launcherProcess -and -not $launcherProcess.HasExited) {
        Stop-Process -Id $launcherProcess.Id -Force -ErrorAction SilentlyContinue
    }
    if ($secondLauncherProcess -and -not $secondLauncherProcess.HasExited) {
        Stop-Process -Id $secondLauncherProcess.Id -Force -ErrorAction SilentlyContinue
    }
    if ($fakeDesktopPid -and (Get-Process -Id $fakeDesktopPid -ErrorAction SilentlyContinue)) {
        Stop-Process -Id $fakeDesktopPid -Force -ErrorAction SilentlyContinue
    }
    if ($launcherProcess) { $launcherProcess.Dispose() }
    if ($secondLauncherProcess) { $secondLauncherProcess.Dispose() }
    if (-not $KeepTemporaryFiles -and (Test-Path -LiteralPath $testRoot)) {
        Remove-Item -LiteralPath $testRoot -Recurse -Force
    }
}
