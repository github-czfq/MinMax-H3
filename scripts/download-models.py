from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys


WORKSPACE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(WORKSPACE / "engine"))

from h3_engine.model_catalog import ModelCatalog, ModelDownloader  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description="Download and verify pinned MiniMax H3 model artifacts")
    parser.add_argument("--manifest", type=Path, default=WORKSPACE / "config" / "models.json")
    parser.add_argument("--destination", type=Path, default=WORKSPACE / "data" / "models")
    parser.add_argument("--only", action="append", default=[])
    parser.add_argument("--pack", default=None)
    parser.add_argument("--mode", choices=("t2v", "first_frame", "last_frame", "first_last_frame", "ref2va"))
    parser.add_argument("--endpoint", default=None)
    args = parser.parse_args()

    catalog = ModelCatalog.load(args.manifest)
    selected = catalog.select(artifact_ids=args.only, pack_id=args.pack, mode=args.mode)
    downloader = ModelDownloader(catalog, args.destination, endpoint=args.endpoint)

    def report(event: dict[str, object]) -> None:
        if event["status"] == "downloading":
            percent = float(event["progress"]) * 100
            speed = float(event["bytes_per_second"]) / 1024 / 1024
            print(f"[{event['artifact_id']}] {percent:6.2f}% {speed:6.1f} MiB/s", end="\r", flush=True)
        else:
            print(json.dumps(event, ensure_ascii=False))

    states = downloader.download_many(selected, progress=report)
    print(json.dumps([state.model_dump() for state in states], ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
