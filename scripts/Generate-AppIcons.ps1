[CmdletBinding()]
param(
    [string]$RepoRoot = (Split-Path -Parent $PSScriptRoot)
)

$ErrorActionPreference = "Stop"
$RepoRoot = [IO.Path]::GetFullPath($RepoRoot)
$source = Join-Path $RepoRoot "logo.png"

if (-not (Test-Path -LiteralPath $source -PathType Leaf)) {
    throw "Logo source is missing: $source"
}

$python = (Get-Command python.exe -ErrorAction SilentlyContinue).Source
if (-not $python) {
    $python = (Get-Command python -ErrorAction SilentlyContinue).Source
}
if (-not $python) {
    throw "Python with Pillow is required to generate application icons."
}

$script = @'
from __future__ import annotations

import hashlib
import io
import json
import struct
import sys
from pathlib import Path

from PIL import Image, ImageDraw, ImageFilter, ImageOps


repo_root = Path(sys.argv[1])
source_path = repo_root / "logo.png"
icon_directory = repo_root / "desktop" / "icons"
brand_asset = repo_root / "app" / "src" / "assets" / "brand-logo.png"
sizes = (16, 20, 24, 32, 40, 48, 64, 128, 256)


def create_master(source: Image.Image) -> Image.Image:
    source = ImageOps.exif_transpose(source).convert("RGB")
    side = min(source.size)
    left = (source.width - side) // 2
    top = (source.height - side) // 2
    source = source.crop((left, top, left + side, top + side))

    # The supplied artwork includes a large dark border. This crop keeps the complete
    # circular flourish while making the mark legible in the Windows 16 px title bar.
    crop = tuple(round(side * value) for value in (0.10, 0.08, 0.90, 0.92))
    artwork = source.crop(crop).resize((896, 896), Image.Resampling.LANCZOS).convert("RGBA")

    master = Image.new("RGBA", (1024, 1024), (0, 0, 0, 0))
    shadow = Image.new("RGBA", master.size, (0, 0, 0, 0))
    ImageDraw.Draw(shadow).rounded_rectangle(
        (48, 56, 976, 984),
        radius=224,
        fill=(0, 0, 0, 148),
    )
    master.alpha_composite(shadow.filter(ImageFilter.GaussianBlur(26)))

    mask = Image.new("L", master.size, 0)
    ImageDraw.Draw(mask).rounded_rectangle(
        (56, 56, 968, 968),
        radius=216,
        fill=255,
    )
    tile = Image.new("RGBA", master.size, (1, 6, 13, 255))
    tile.putalpha(mask)
    master.alpha_composite(tile)

    artwork_layer = Image.new("RGBA", master.size, (0, 0, 0, 0))
    artwork_layer.alpha_composite(artwork, (64, 64))
    artwork_layer.putalpha(Image.composite(artwork_layer.getchannel("A"), Image.new("L", master.size, 0), mask))
    master.alpha_composite(artwork_layer)

    border = Image.new("RGBA", master.size, (0, 0, 0, 0))
    ImageDraw.Draw(border).rounded_rectangle(
        (56, 56, 967, 967),
        radius=216,
        outline=(40, 207, 166, 125),
        width=12,
    )
    master.alpha_composite(border)

    outer_mask = Image.new("L", master.size, 0)
    ImageDraw.Draw(outer_mask).rounded_rectangle(
        (12, 12, 1012, 1012),
        radius=252,
        fill=255,
    )
    master.putalpha(Image.composite(master.getchannel("A"), Image.new("L", master.size, 0), outer_mask))
    return master


def encode_png(image: Image.Image) -> bytes:
    output = io.BytesIO()
    image.save(output, format="PNG", optimize=True)
    return output.getvalue()


def write_ico(frames: list[tuple[int, bytes]], path: Path) -> None:
    # Tauri decodes only the first ICO entry for its runtime window image. Keep
    # 16 px first while retaining every Windows shell/DPI size in the same file.
    offset = 6 + (16 * len(frames))
    directory = bytearray(struct.pack("<HHH", 0, 1, len(frames)))
    payload = bytearray()
    for size, png in frames:
        encoded_size = 0 if size == 256 else size
        directory.extend(
            struct.pack(
                "<BBBBHHII",
                encoded_size,
                encoded_size,
                0,
                0,
                1,
                32,
                len(png),
                offset,
            )
        )
        payload.extend(png)
        offset += len(png)
    path.write_bytes(bytes(directory + payload))


icon_directory.mkdir(parents=True, exist_ok=True)
brand_asset.parent.mkdir(parents=True, exist_ok=True)

with Image.open(source_path) as source:
    master = create_master(source)

frames: list[tuple[int, bytes]] = []
frame_images: dict[int, Image.Image] = {}
for size in sizes:
    frame = master.resize((size, size), Image.Resampling.LANCZOS)
    alpha = frame.getchannel("A")
    alpha = alpha.point(lambda value: 0 if value < 4 else value)
    frame.putalpha(alpha)
    frame_images[size] = frame
    frames.append((size, encode_png(frame)))
    frame.save(icon_directory / f"{size}x{size}.png", optimize=True)

frame_images[128].save(brand_asset, optimize=True)
frame_images[256].save(icon_directory / "icon-256.png", optimize=True)
master.resize((512, 512), Image.Resampling.LANCZOS).save(icon_directory / "icon.png", optimize=True)
write_ico(frames, icon_directory / "icon.ico")

summary = {
    "source": str(source_path),
    "sourceSha256": hashlib.sha256(source_path.read_bytes()).hexdigest().upper(),
    "icoSizes": list(sizes),
    "icoFirstFrame": sizes[0],
    "masterAlphaExtrema": master.getchannel("A").getextrema(),
    "masterAlphaBounds": master.getchannel("A").getbbox(),
}
print(json.dumps(summary, ensure_ascii=True, separators=(",", ":")))
'@

$script | & $python - $RepoRoot
if ($LASTEXITCODE -ne 0) {
    throw "Application icon generation failed with exit code $LASTEXITCODE."
}
