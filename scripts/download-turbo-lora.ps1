param(
    [string]$Destination = ""
)

$ErrorActionPreference = "Stop"
$workspace = Split-Path -Parent $PSScriptRoot
$target = if ($Destination) {
    [System.IO.Path]::GetFullPath($Destination)
} else {
    Join-Path $workspace "data\models\loras\minimax_h3_turbo_4step_ckpt500.safetensors"
}
$partial = "$target.part"
$expectedSize = 779849872
$expectedSha256 = "82D0ACFF583B04AD9A4238A7440B584B56094BFB7C4FDB2981F67C7A4784B62D"
$revision = "c842a8f9a4043d7a8d0c0b495e20417fa10e5d62"
$url = "https://huggingface.co/larryvrh/MiniMax-H3-Turbo-Lora/resolve/$revision/minimax_h3_turbo_4step_ckpt500.safetensors"

New-Item -ItemType Directory -Force (Split-Path -Parent $target) | Out-Null

if (Test-Path -LiteralPath $target) {
    $existing = Get-Item -LiteralPath $target
    if ($existing.Length -eq $expectedSize -and (Get-FileHash -LiteralPath $target -Algorithm SHA256).Hash -eq $expectedSha256) {
        Write-Host "Turbo LoRA is already verified: $target"
        exit 0
    }
    throw "An unverified file already exists at $target. Move it aside before downloading the pinned checkpoint."
}

Write-Host "Downloading pinned MiniMax H3 Turbo LoRA ckpt500..."
& curl.exe --location --fail --retry 10 --retry-delay 3 --continue-at - --output $partial $url
if ($LASTEXITCODE -ne 0) {
    throw "Turbo LoRA download failed with curl exit code $LASTEXITCODE. Re-run this script to resume."
}

$download = Get-Item -LiteralPath $partial
if ($download.Length -ne $expectedSize) {
    throw "Turbo LoRA size mismatch: $($download.Length), expected $expectedSize. Re-run to resume."
}
$digest = (Get-FileHash -LiteralPath $partial -Algorithm SHA256).Hash
if ($digest -ne $expectedSha256) {
    throw "Turbo LoRA SHA256 mismatch: $digest"
}

Move-Item -LiteralPath $partial -Destination $target
Write-Host "Verified Turbo LoRA installed: $target"
