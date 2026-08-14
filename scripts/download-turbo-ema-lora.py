from __future__ import annotations

import argparse
import hashlib
import os
import time
import urllib.request
from pathlib import Path


REPOSITORY_COMMIT = "7a44622816e16032cb0b6d044d8820da39a1dfdc"
FILENAME = "minimax_h3_turbo_4step_ema_ckpt850.safetensors"
EXPECTED_SIZE = 779_849_816
EXPECTED_SHA256 = "5a6eeba171cf183020a4ad48774bb2968f29f8168afd6ec17a04987f3528b4ea"
DOWNLOAD_URL = (
    "https://huggingface.co/larryvrh/MiniMax-H3-Turbo-Lora/resolve/"
    f"{REPOSITORY_COMMIT}/{FILENAME}"
)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def download(target: Path, *, attempts: int = 20) -> Path:
    target = target.expanduser().resolve()
    partial = target.with_suffix(target.suffix + ".part")
    target.parent.mkdir(parents=True, exist_ok=True)

    if target.is_file():
        if target.stat().st_size == EXPECTED_SIZE and sha256_file(target) == EXPECTED_SHA256:
            print(f"Already verified: {target}")
            return target
        raise RuntimeError(f"Unverified target already exists: {target}")

    for attempt in range(1, attempts + 1):
        offset = partial.stat().st_size if partial.exists() else 0
        if offset > EXPECTED_SIZE:
            partial.unlink()
            offset = 0

        headers = {"User-Agent": "H3-Studio/0.1"}
        if offset:
            headers["Range"] = f"bytes={offset}-"

        print(
            f"Downloading {FILENAME}: attempt {attempt}/{attempts}, "
            f"resume at {offset / 1024 / 1024:.1f} MiB"
        )
        request = urllib.request.Request(DOWNLOAD_URL, headers=headers)
        try:
            with urllib.request.urlopen(request, timeout=120) as response:
                if offset and response.status != 206:
                    partial.unlink(missing_ok=True)
                    offset = 0
                mode = "ab" if offset else "wb"
                downloaded = offset
                started = time.monotonic()
                last_report = started
                with partial.open(mode) as handle:
                    while block := response.read(4 * 1024 * 1024):
                        handle.write(block)
                        downloaded += len(block)
                        now = time.monotonic()
                        if now - last_report >= 5:
                            elapsed = max(now - started, 0.001)
                            speed = (downloaded - offset) / elapsed / 1024 / 1024
                            print(
                                f"  {downloaded / EXPECTED_SIZE:.1%} "
                                f"({downloaded / 1024 / 1024:.1f} MiB) at {speed:.1f} MiB/s",
                                flush=True,
                            )
                            last_report = now
        except (OSError, TimeoutError) as error:
            print(f"  connection interrupted: {error}")

        current_size = partial.stat().st_size if partial.exists() else 0
        if current_size == EXPECTED_SIZE:
            digest = sha256_file(partial)
            if digest != EXPECTED_SHA256:
                raise RuntimeError(f"SHA256 mismatch: {digest}")
            os.replace(partial, target)
            print(f"Verified: {target}\nSHA256: {digest}")
            return target
        if current_size > EXPECTED_SIZE:
            partial.unlink()
        else:
            print(f"  incomplete: {current_size}/{EXPECTED_SIZE} bytes; retrying")

    raise RuntimeError(f"Download did not finish after {attempts} attempts: {partial}")


def main() -> int:
    workspace = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description="Download the pinned MiniMax H3 EMA ckpt850 Turbo LoRA")
    parser.add_argument(
        "--destination",
        type=Path,
        default=workspace / "data" / "models" / "loras" / FILENAME,
    )
    args = parser.parse_args()
    download(args.destination)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
