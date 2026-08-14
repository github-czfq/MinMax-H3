[CmdletBinding()]
param([Parameter(ValueFromRemainingArguments = $true)][string[]]$DesktopArguments)

Set-StrictMode -Version Latest
$ErrorActionPreference = "Stop"
$ProgressPreference = "SilentlyContinue"

try {
    [Console]::OutputEncoding = [Text.UTF8Encoding]::new($false)
    [Console]::InputEncoding = [Text.UTF8Encoding]::new($false)
    [Console]::Title = "MiniMax H3 Studio - Detailed Logs"
} catch {
    # The launcher also works when no interactive console is attached.
}

$root = Split-Path -Parent $MyInvocation.MyCommand.Path
$configurationPath = Join-Path $root "config\portable.json"
if (-not (Test-Path -LiteralPath $configurationPath -PathType Leaf)) {
    throw "Portable configuration is missing: $configurationPath"
}
$configuration = Get-Content -LiteralPath $configurationPath -Raw -Encoding UTF8 | ConvertFrom-Json

function Resolve-PortablePath {
    param([string]$Value)
    if (-not $Value) { return $null }
    if ([IO.Path]::IsPathRooted($Value)) { return [IO.Path]::GetFullPath($Value) }
    return [IO.Path]::GetFullPath((Join-Path $root $Value))
}

$python = Resolve-PortablePath $configuration.runtime.python
$ffmpeg = Resolve-PortablePath $configuration.runtime.ffmpegDirectory
$data = Resolve-PortablePath $configuration.dataDirectory
$library = Resolve-PortablePath $configuration.libraryDirectory
$promptTemplate = Resolve-PortablePath $configuration.promptTemplate
$desktop = Join-Path $root "H3-Studio.exe"
foreach ($required in @($python, $desktop, (Join-Path $ffmpeg "ffmpeg.exe"), (Join-Path $ffmpeg "ffprobe.exe"))) {
    if (-not (Test-Path -LiteralPath $required -PathType Leaf)) {
        throw "Required portable executable is missing: $required"
    }
}

New-Item -ItemType Directory -Force -Path `
    $data, $library, (Join-Path $library "projects"), `
    (Join-Path $data "state"), (Join-Path $data "config"), (Join-Path $data "models"), `
    (Join-Path $data "logs"), (Join-Path $data "cache"), (Join-Path $data "backups"), `
    (Join-Path $data "crash-reports") | Out-Null

$modelRoots = [Collections.Generic.List[string]]::new()
$managedModels = Join-Path $data "models"
$modelRoots.Add($managedModels)
foreach ($configuredRoot in @($configuration.externalModelRoots)) {
    $resolved = Resolve-PortablePath ([string]$configuredRoot)
    if ($resolved -and (Test-Path -LiteralPath $resolved -PathType Container)) {
        $modelRoots.Add($resolved)
    }
}

$env:H3_STUDIO_ROOT = $root
$env:H3_STUDIO_PYTHON = $python
$env:H3_STUDIO_FFMPEG_DIR = $ffmpeg
$env:H3_STUDIO_DISTRIBUTION = "portable"
$env:H3_STORAGE_MODE = "portable"
$env:H3_STUDIO_RELEASE_STRICT = "1"
$env:H3_STUDIO_DATA_DIR = $data
$env:H3_STUDIO_LIBRARY_DIR = $library
$env:H3_LIBRARY_DIR = $library
$env:H3_MODEL_ROOTS = $modelRoots -join ";"
$env:H3_PROMPT_TEMPLATE = $promptTemplate
$env:H3_ENGINE_MODULE = "h3_engine"
$env:H3_STUDIO_PORTABLE_LAUNCHED = "1"
$env:H3_STUDIO_LAUNCHER_PID = [string]$PID
$env:H3_STUDIO_LAUNCHER_STARTED_FILETIME = [string](Get-Process -Id $PID).StartTime.ToUniversalTime().ToFileTimeUtc()
$env:PYTHONNOUSERSITE = "1"
$env:PYTHONDONTWRITEBYTECODE = "1"
$env:PYTHONUNBUFFERED = "1"
$env:HF_HOME = Join-Path $data "cache\huggingface"
$env:TORCH_HOME = Join-Path $data "cache\torch"
$runtimeScripts = Join-Path (Split-Path -Parent $python) "Scripts"
$runtimePathEntries = @($ffmpeg)
if (Test-Path -LiteralPath $runtimeScripts -PathType Container) {
    $runtimePathEntries += $runtimeScripts
}
$env:PATH = ($runtimePathEntries -join ";") + ";" + $env:PATH

function Write-LauncherLine {
    param(
        [ValidateSet("INFO", "STDOUT", "STDERR", "ERROR")][string]$Level,
        [string]$Message
    )

    if ($null -eq $Message) { return }
    $safeMessage = $Message `
        -replace '(?i)([?&](?:token|access[_-]?token|api[_-]?key)=)[^&\s"'']+', '$1<redacted>' `
        -replace '(?i)(\bbearer\s+)[A-Za-z0-9._~+\-/=]{8,}', '$1<redacted>' `
        -replace '(?i)((?:token|access[_-]?token|api[_ -]?key)\s*[:=]\s*["'']?)[^\s,;}"'']+', '$1<redacted>'
    $stamp = Get-Date -Format "HH:mm:ss.fff"
    Write-Host "[$stamp][$Level] $safeMessage"
}

function Reset-SessionLog {
    param([string]$Path)

    $stream = $null
    try {
        $stream = [IO.FileStream]::new(
            $Path,
            [IO.FileMode]::Create,
            [IO.FileAccess]::Write,
            [IO.FileShare]::ReadWrite -bor [IO.FileShare]::Delete
        )
    } finally {
        if ($stream) { $stream.Dispose() }
    }
}

function New-LogTailState {
    param(
        [string]$Path,
        [ValidateSet("STDOUT", "STDERR")][string]$Level
    )

    [pscustomobject]@{
        Path = $Path
        Level = $Level
        Stream = $null
        Reader = $null
    }
}

function Open-LogTail {
    param([pscustomobject]$State)

    if ($State.Reader -or -not (Test-Path -LiteralPath $State.Path -PathType Leaf)) { return }
    $State.Stream = [IO.FileStream]::new(
        $State.Path,
        [IO.FileMode]::Open,
        [IO.FileAccess]::Read,
        [IO.FileShare]::ReadWrite -bor [IO.FileShare]::Delete
    )
    $State.Reader = [IO.StreamReader]::new($State.Stream, [Text.UTF8Encoding]::new($false), $true)
}

function Read-LogTail {
    param([pscustomobject]$State)

    Open-LogTail $State
    if (-not $State.Reader) { return }
    while (-not $State.Reader.EndOfStream) {
        Write-LauncherLine -Level $State.Level -Message $State.Reader.ReadLine()
    }
}

function Close-LogTail {
    param([pscustomobject]$State)

    if ($State.Reader) { $State.Reader.Dispose() }
    if ($State.Stream) { $State.Stream.Dispose() }
    $State.Reader = $null
    $State.Stream = $null
}

$stdoutLog = Join-Path $data "logs\backend.stdout.log"
$stderrLog = Join-Path $data "logs\backend.stderr.log"
$mutexHash = [Security.Cryptography.SHA256]::Create()
try {
    $mutexBytes = $mutexHash.ComputeHash([Text.Encoding]::UTF8.GetBytes($root.ToUpperInvariant()))
} finally {
    $mutexHash.Dispose()
}
$mutexName = "Local\MiniMaxH3Studio-" + (($mutexBytes | ForEach-Object { $_.ToString("x2") }) -join "").Substring(0, 24)
$instanceMutex = [Threading.Mutex]::new($false, $mutexName)
$instanceMutexOwned = $false
$tails = @()
$desktopProcess = $null
try {
    try {
        $instanceMutexOwned = $instanceMutex.WaitOne(0, $false)
    } catch [Threading.AbandonedMutexException] {
        $instanceMutexOwned = $true
    }
    if (-not $instanceMutexOwned) {
        Write-LauncherLine -Level "ERROR" -Message "MiniMax H3 Studio is already running from this portable folder."
        exit 2
    }

Reset-SessionLog $stdoutLog
Reset-SessionLog $stderrLog
$tails = @(
    (New-LogTailState -Path $stdoutLog -Level "STDOUT"),
    (New-LogTailState -Path $stderrLog -Level "STDERR")
)

Write-LauncherLine -Level "INFO" -Message "MiniMax H3 Studio portable launcher"
Write-LauncherLine -Level "INFO" -Message "Application: $desktop"
Write-LauncherLine -Level "INFO" -Message "Data directory: $data"
Write-LauncherLine -Level "INFO" -Message "Library directory: $library"
Write-LauncherLine -Level "INFO" -Message "Model roots configured: $($modelRoots.Count)"
Write-LauncherLine -Level "INFO" -Message "Detailed logs: $stdoutLog ; $stderrLog"

    $startProcessArguments = @{ FilePath = $desktop; PassThru = $true }
    if ($DesktopArguments -and $DesktopArguments.Count -gt 0) {
        $startProcessArguments.ArgumentList = $DesktopArguments
    }
    $desktopProcess = Start-Process @startProcessArguments
    Write-LauncherLine -Level "INFO" -Message "Desktop process started (PID $($desktopProcess.Id)). Waiting for backend logs..."

    while (-not $desktopProcess.HasExited) {
        foreach ($tail in $tails) { Read-LogTail $tail }
        Start-Sleep -Milliseconds 150
        $desktopProcess.Refresh()
    }

    foreach ($tail in $tails) { Read-LogTail $tail }
    Write-LauncherLine -Level "INFO" -Message "Desktop process exited with code $($desktopProcess.ExitCode)."
    exit $desktopProcess.ExitCode
} catch {
    Write-LauncherLine -Level "ERROR" -Message $_.Exception.ToString()
    exit 1
} finally {
    foreach ($tail in $tails) { Close-LogTail $tail }
    if ($desktopProcess -and -not $desktopProcess.HasExited) {
        Stop-Process -Id $desktopProcess.Id -Force -ErrorAction SilentlyContinue
        Wait-Process -Id $desktopProcess.Id -Timeout 20 -ErrorAction SilentlyContinue
    }
    if ($desktopProcess) { $desktopProcess.Dispose() }
    if ($instanceMutexOwned) { $instanceMutex.ReleaseMutex() }
    $instanceMutex.Dispose()
}
