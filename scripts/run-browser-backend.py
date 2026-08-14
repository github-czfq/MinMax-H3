from __future__ import annotations

import argparse
import os
import runpy
import shutil
import sys
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the H3 Studio sidecar for loopback browser testing")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--token", default="h3-local-dev")
    parser.add_argument("--log-level", default="info")
    args = parser.parse_args()

    root = Path(__file__).resolve().parents[1]
    backend_root = root / "backend"
    engine_root = root / "engine"
    development_packages = root / ".venv-h3" / "Lib" / "site-packages"
    sys.path[:0] = [str(path) for path in (backend_root, engine_root) if path.is_dir()]
    if development_packages.is_dir() and str(development_packages) not in sys.path:
        # Keep reviewed packages from the bundled runtime ahead of dev-only fallbacks.
        sys.path.append(str(development_packages))

    data_root = root / "data"
    library_root = data_root / "library"
    defaults = {
        "H3_STUDIO_ROOT": str(root),
        "H3_STUDIO_TOKEN": args.token,
        "H3_STUDIO_HOST": "127.0.0.1",
        "H3_STUDIO_PORT": str(args.port),
        "H3_STORAGE_MODE": "development",
        "H3_STUDIO_DISTRIBUTION": "development",
        "H3_STUDIO_DATA_DIR": str(data_root),
        "H3_STUDIO_LIBRARY_DIR": str(library_root),
        "H3_LIBRARY_DIR": str(library_root),
        "H3_MODEL_ROOTS": str(data_root / "models"),
        "H3_PROMPT_TEMPLATE": str(
            root / "config" / "prompts" / "templates" / "full-reference-rewrite.txt"
        ),
        "H3_OFFICIAL_PROMPT_SKILL": str(root / "config" / "prompts" / "official" / "minimax-h3"),
        "PYTHONNOUSERSITE": "1",
        "PYTHONDONTWRITEBYTECODE": "1",
    }
    for key, value in defaults.items():
        os.environ.setdefault(key, value)

    ffmpeg = shutil.which("ffmpeg.exe") or shutil.which("ffmpeg")
    if ffmpeg:
        os.environ.setdefault("H3_STUDIO_FFMPEG_DIR", str(Path(ffmpeg).resolve().parent))

    sys.argv = [
        "h3studio_backend",
        "--port",
        str(args.port),
        "--log-level",
        args.log_level,
    ]
    runpy.run_module("h3studio_backend", run_name="__main__")


if __name__ == "__main__":
    main()
