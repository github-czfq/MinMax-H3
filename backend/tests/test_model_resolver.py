from __future__ import annotations

import json
import os
import struct
import threading
import time
from pathlib import Path

from fastapi.testclient import TestClient

from h3studio_backend.database import Database
from h3studio_backend.model_resolver import ModelResolver


def _fake_safetensors(path, tensors=None, metadata=None):
    tensors = tensors or {
        "weight": {"dtype": "F32", "shape": [1], "data_offsets": [0, 4]},
    }
    header = json.dumps(
        {
            **tensors,
            "__metadata__": metadata or {"source": "unit-test"},
        },
        separators=(",", ":"),
    ).encode("utf-8")
    path.write_bytes(struct.pack("<Q", len(header)) + header + b"\x00\x00\x00\x00")


def test_w4a8_model_is_discovered_but_marked_runtime_unsupported(
    client: TestClient,
    auth,
    settings,
):
    root = settings.model_roots[0]
    model = root / "minimax_h3_fl2va_pruned_w4a8_mixed.safetensors"
    _fake_safetensors(
        model,
        {
            "blocks.0.attn.out_proj.weight": {
                "dtype": "I8",
                "shape": [5376, 1792],
                "data_offsets": [0, 9633792],
            },
            "blocks.0.attn.out_proj.weight_s_rel": {
                "dtype": "F8_E4M3",
                "shape": [5376, 224],
                "data_offsets": [9633792, 10838016],
            },
            "blocks.0.attn.out_proj.weight_s_channel": {
                "dtype": "F32",
                "shape": [5376],
                "data_offsets": [10838016, 10859520],
            },
            "blocks.0.attn.out_proj.weight_codebook": {
                "dtype": "F32",
                "shape": [16],
                "data_offsets": [10859520, 10859584],
            },
        },
        {
            "_quantization_metadata": json.dumps(
                {
                    "layers": {
                        "blocks.0.attn.out_proj": {
                            "format": "asym_w4a8_int8",
                            "group_size": 16,
                            "convrot": True,
                            "convrot_groupsize": 256,
                        }
                    }
                }
            )
        },
    )

    response = client.post(
        "/v1/models/scan",
        headers=auth,
        json={"paths": [str(root)], "hash_mode": "quick"},
    )

    assert response.status_code == 200
    record = next(item for item in response.json()["models"] if item["path"] == str(model.resolve()))
    assert record["role"] == "dit"
    assert record["family"] == "fl2va"
    assert record["compatibility"] == "unsupported"
    assert record["error"] is None
    assert record["metadata"]["quantization"] == {
        "formats": ["asym_w4a8_int8"],
        "layer_count": 1,
        "runtime_supported": False,
        "unsupported_formats": ["asym_w4a8_int8"],
        "reason": (
            "The direct WanGP/MMGP runtime has no W4A8 weight loader or offload handler. "
            "This experimental ComfyUI format is detected but cannot be selected for generation."
        ),
    }


def test_read_only_model_scan_ignores_partial_files(client: TestClient, auth, settings):
    root = settings.model_roots[0]
    model = root / "MiniMax-H3-FL2VA-rank8-int8.safetensors"
    partial = root / "qwen_nvfp4.safetensors.qkdownloading"
    _fake_safetensors(model)
    partial.write_bytes(b"partial")

    response = client.post(
        "/v1/models/scan",
        headers=auth,
        json={"paths": [str(root)], "hash_mode": "quick"},
    )
    assert response.status_code == 200
    result = response.json()
    assert result["scanned"] == 1
    assert result["skipped_partial"] == 1
    assert result["models"][0]["family"] == "fl2va"
    assert result["models"][0]["tensor_count"] == 1
    assert result["models"][0]["fingerprint"].startswith("quick:")
    assert model.exists() and partial.exists()

    listed = client.get("/v1/models", headers=auth).json()
    scanned = [
        item
        for item in listed["items"]
        if Path(item["path"]).resolve() == model.resolve()
    ]
    assert len(scanned) == 1
    assert scanned[0]["metadata"]["metadata"]["source"] == "unit-test"


def test_video_vae_structure_overrides_misleading_filename(client: TestClient, auth, settings):
    root = settings.model_roots[0]
    model = root / "misleading_audio_vae.safetensors"
    _fake_safetensors(
        model,
        {
            "latents_mean": {"dtype": "F32", "shape": [24], "data_offsets": [0, 96]},
            "latents_std": {"dtype": "F32", "shape": [24], "data_offsets": [96, 192]},
            "post_quant_conv.weight": {
                "dtype": "F16",
                "shape": [24, 24, 1, 1, 1],
                "data_offsets": [192, 1344],
            },
            "quant_conv.weight": {
                "dtype": "F16",
                "shape": [48, 48, 1, 1, 1],
                "data_offsets": [1344, 5952],
            },
        },
    )

    result = client.post(
        "/v1/models/scan",
        headers=auth,
        json={"paths": [str(root)], "hash_mode": "quick"},
    ).json()

    record = result["models"][0]
    assert record["role"] == "vae_video"
    assert record["family"] == "h3_video_vae"
    assert record["metadata"]["architecture"]["latent_channels"] == 24
    assert record["metadata"]["architecture"]["dimensionality"] == "3D"
    assert record["metadata"]["architecture"]["source"] == "tensor_structure"
    assert record["metadata"]["tensor_shape_sample"]["post_quant_conv.weight"] == [24, 24, 1, 1, 1]
    assert record["metadata"]["tensor_dtype_sample"]["post_quant_conv.weight"] == "F16"


def test_audio_vae_structure_overrides_misleading_filename(client: TestClient, auth, settings):
    root = settings.model_roots[0]
    model = root / "misleading_video_vae.safetensors"
    _fake_safetensors(
        model,
        {
            "mean_proj.weight": {
                "dtype": "F32",
                "shape": [32, 32, 1],
                "data_offsets": [0, 4096],
            },
            "logs_proj.weight": {
                "dtype": "F32",
                "shape": [32, 32, 1],
                "data_offsets": [4096, 8192],
            },
            "dec_in_proj.weight": {
                "dtype": "F32",
                "shape": [2048, 32, 1],
                "data_offsets": [8192, 270336],
            },
            "pre_block.proj.weight": {
                "dtype": "F32",
                "shape": [32, 2048],
                "data_offsets": [270336, 532480],
            },
        },
    )

    result = client.post(
        "/v1/models/scan",
        headers=auth,
        json={"paths": [str(root)], "hash_mode": "quick"},
    ).json()

    record = result["models"][0]
    assert record["role"] == "vae_audio"
    assert record["family"] == "h3_audio_vae"
    assert record["metadata"]["architecture"]["latent_channels"] == 32
    assert record["metadata"]["architecture"]["dimensionality"] == "2D"
    assert record["metadata"]["architecture"]["source"] == "tensor_structure"
    assert record["metadata"]["tensor_info_sample"][0] == {
        "name": "mean_proj.weight",
        "dtype": "F32",
        "shape": [32, 32, 1],
    }


def test_vae_filename_is_only_a_fallback_when_structure_is_unknown(client: TestClient, auth, settings):
    root = settings.model_roots[0]
    model = root / "MiniMax-H3-audio_vae_fp32.safetensors"
    _fake_safetensors(model)

    result = client.post(
        "/v1/models/scan",
        headers=auth,
        json={"paths": [str(root)], "hash_mode": "quick"},
    ).json()

    record = result["models"][0]
    assert record["role"] == "vae_audio"
    assert record["family"] == "h3_audio_vae"
    assert "architecture" not in record["metadata"]


def test_lora_directory_classifies_h3_turbo_weights(client: TestClient, auth, settings):
    model = settings.model_roots[0] / "loras" / "minimax_h3_turbo_4step_ckpt500.safetensors"
    model.parent.mkdir()
    _fake_safetensors(model)

    result = client.post(
        "/v1/models/scan",
        headers=auth,
        json={"paths": [str(settings.model_roots[0])], "hash_mode": "quick"},
    ).json()

    record = next(item for item in result["models"] if item["path"] == str(model.resolve()))
    assert record["role"] == "turbo_lora"
    assert record["family"] == "minimax_h3_turbo"
    assert record["compatibility"] == "candidate"


def test_unchanged_quick_scan_reuses_cached_safetensors_metadata(
    tmp_path: Path,
    monkeypatch,
):
    import h3studio_backend.model_resolver as resolver_module

    database = Database(tmp_path / "state" / "models.sqlite3")
    database.initialize()
    root = tmp_path / "models"
    root.mkdir()
    model = root / "MiniMax-H3-FL2VA-rank8-int8.safetensors"
    _fake_safetensors(model)
    resolver = ModelResolver(database, (root,))
    first = resolver.scan(hash_mode="quick")

    monkeypatch.setattr(
        resolver_module,
        "_safetensors_header",
        lambda _path: (_ for _ in ()).throw(AssertionError("unchanged header was reparsed")),
    )
    second = resolver.scan(hash_mode="quick")

    assert second["models"][0]["metadata"] == first["models"][0]["metadata"]
    assert second["models"][0]["fingerprint"] == first["models"][0]["fingerprint"]


def test_quick_scan_upgrades_cached_unknown_lora_classification(tmp_path: Path):
    database = Database(tmp_path / "state" / "models.sqlite3")
    database.initialize()
    root = tmp_path / "models"
    model = root / "loras" / "minimax_h3_turbo_4step_ckpt500.safetensors"
    model.parent.mkdir(parents=True)
    _fake_safetensors(model)
    stat = model.stat()
    database.upsert_models(
        [
            {
                "path": str(model.resolve()),
                "name": model.name,
                "role": "unknown",
                "family": "unknown",
                "size_bytes": stat.st_size,
                "modified_ns": stat.st_mtime_ns,
                "fingerprint": "quick:" + "0" * 64,
                "hash_mode": "quick",
                "tensor_count": 1,
                "metadata": {"metadata": {"source": "old-cache"}},
                "compatibility": "unverified",
                "error": None,
                "scanned_at": "2026-08-12T00:00:00.000Z",
            }
        ]
    )

    record = ModelResolver(database, (root,)).scan(hash_mode="quick")["models"][0]

    assert record["role"] == "turbo_lora"
    assert record["family"] == "minimax_h3_turbo"
    assert record["compatibility"] == "candidate"


def test_weaker_scan_does_not_discard_cached_sha256(tmp_path: Path):
    database = Database(tmp_path / "state" / "models.sqlite3")
    database.initialize()
    root = tmp_path / "models"
    root.mkdir()
    model = root / "MiniMax-H3-FL2VA-rank8-int8.safetensors"
    _fake_safetensors(model)
    resolver = ModelResolver(database, (root,))
    verified = resolver.scan(hash_mode="sha256")["models"][0]

    unverified_request = resolver.scan(hash_mode="none")["models"][0]

    assert unverified_request["hash_mode"] == "sha256"
    assert unverified_request["fingerprint"] == verified["fingerprint"]


def test_successful_scan_prunes_only_missing_records_in_the_scanned_root(tmp_path: Path):
    database = Database(tmp_path / "state" / "models.sqlite3")
    database.initialize()
    first_root = tmp_path / "first"
    second_root = tmp_path / "second"
    first_root.mkdir()
    second_root.mkdir()
    first_model = first_root / "first.bin"
    second_model = second_root / "second.bin"
    first_model.write_bytes(b"first")
    second_model.write_bytes(b"second")
    resolver = ModelResolver(database, (first_root, second_root))

    initial = resolver.scan(hash_mode="none")
    assert initial["scanned"] == 2
    first_model.unlink()

    result = resolver.scan((first_root,), hash_mode="none")

    assert result["pruned"] == 1
    assert result["pruned_paths"] == [str(first_model.resolve())]
    assert [record["path"] for record in database.list_models()] == [str(second_model.resolve())]
    assert second_model.read_bytes() == b"second"


def test_failed_or_missing_root_scan_never_prunes_cached_records(
    tmp_path: Path,
    monkeypatch,
):
    import h3studio_backend.model_resolver as resolver_module

    database = Database(tmp_path / "state" / "models.sqlite3")
    database.initialize()
    root = tmp_path / "models"
    root.mkdir()
    model = root / "model.bin"
    model.write_bytes(b"model")
    resolver = ModelResolver(database, (root,))
    resolver.scan(hash_mode="none")
    model.unlink()

    def failing_walk(*_args, onerror=None, **_kwargs):
        assert onerror is not None
        onerror(PermissionError("scan denied"))
        return ()

    monkeypatch.setattr(resolver_module.os, "walk", failing_walk)
    failed = resolver.scan((root,), hash_mode="none")

    assert failed["pruned"] == 0
    assert failed["pruned_paths"] == []
    assert any("PermissionError" in error for error in failed["errors"])
    assert [record["path"] for record in database.list_models()] == [str(model.resolve())]

    monkeypatch.undo()
    root.rmdir()
    missing = resolver.scan((root,), hash_mode="none")

    assert missing["missing_roots"] == [str(root.resolve())]
    assert missing["pruned"] == 0
    assert [record["path"] for record in database.list_models()] == [str(model.resolve())]


def test_stale_pruning_retains_existing_unscanned_paths_and_stat_errors(
    tmp_path: Path,
    monkeypatch,
):
    database = Database(tmp_path / "state" / "models.sqlite3")
    database.initialize()
    root = tmp_path / "models"
    root.mkdir()
    model = root / "legacy.unsupported"
    model.write_bytes(b"legacy")
    database.upsert_models(
        [
            {
                "path": str(model.resolve()),
                "name": model.name,
                "role": "unknown",
                "family": "unknown",
                "size_bytes": model.stat().st_size,
                "modified_ns": model.stat().st_mtime_ns,
                "fingerprint": None,
                "hash_mode": "none",
                "tensor_count": None,
                "metadata": {},
                "compatibility": "unverified",
                "error": None,
                "scanned_at": "2026-08-12T00:00:00.000Z",
            }
        ]
    )
    resolver = ModelResolver(database, (root,))

    existing = resolver.scan(hash_mode="none")
    assert existing["scanned"] == 0
    assert existing["pruned"] == 0
    assert len(database.list_models()) == 1

    original_lstat = Path.lstat

    def denied_lstat(path: Path):
        if path == model:
            raise PermissionError("stat denied")
        return original_lstat(path)

    monkeypatch.setattr(Path, "lstat", denied_lstat)
    retained = resolver.scan(hash_mode="none")

    assert retained["pruned"] == 0
    assert len(database.list_models()) == 1
    assert model.read_bytes() == b"legacy"


def _write_scan_catalog(path: Path, artifacts: list[dict[str, object]]) -> Path:
    path.write_text(
        json.dumps(
            {
                "manifest_version": 2,
                "models": artifacts,
                "auxiliary": [],
                "accelerators": [],
            }
        ),
        encoding="utf-8",
    )
    return path


def test_sha256_scan_hashes_only_catalog_name_and_size_candidates(
    tmp_path: Path,
    monkeypatch,
):
    import h3studio_backend.model_resolver as resolver_module

    root = tmp_path / "models"
    root.mkdir()
    matching = root / "wanted.bin"
    wrong_size = root / "alias.bin"
    unrelated = root / "unrelated.bin"
    matching.write_bytes(b"matching")
    wrong_size.write_bytes(b"wrong-size")
    unrelated.write_bytes(b"unrelated")
    catalog = _write_scan_catalog(
        tmp_path / "models.json",
        [
            {
                "id": "wanted",
                "kind": "test",
                "canonical_path": matching.name,
                "aliases": [wrong_size.name],
                "size": matching.stat().st_size,
                "sha256": "0" * 64,
            }
        ],
    )
    hashed: list[Path] = []
    original_full_hash = resolver_module._full_hash

    def counted_full_hash(path: Path) -> str:
        hashed.append(path)
        return original_full_hash(path)

    monkeypatch.setattr(resolver_module, "_full_hash", counted_full_hash)
    database = Database(tmp_path / "state" / "models.sqlite3")
    database.initialize()

    report = ModelResolver(database, (root,), catalog_path=catalog).scan(hash_mode="sha256")
    records = {record["name"]: record for record in report["models"]}

    assert hashed == [matching]
    assert records[matching.name]["fingerprint"].startswith("sha256:")
    assert records[matching.name]["hash_mode"] == "sha256"
    assert records[wrong_size.name]["fingerprint"].startswith("quick:")
    assert records[wrong_size.name]["hash_mode"] == "quick"
    assert records[unrelated.name]["fingerprint"].startswith("quick:")
    assert report["hashed"] == 1
    assert report["catalog_skipped_hashes"] == 2


def test_catalog_targeted_sha256_scan_reuses_verified_digest(tmp_path: Path, monkeypatch):
    import h3studio_backend.model_resolver as resolver_module

    root = tmp_path / "models"
    root.mkdir()
    model = root / "wanted.bin"
    model.write_bytes(b"matching")
    catalog = _write_scan_catalog(
        tmp_path / "models.json",
        [
            {
                "id": "wanted",
                "kind": "test",
                "canonical_path": model.name,
                "size": model.stat().st_size,
                "sha256": "0" * 64,
            }
        ],
    )
    database = Database(tmp_path / "state" / "models.sqlite3")
    database.initialize()
    resolver = ModelResolver(database, (root,), catalog_path=catalog)
    first = resolver.scan(hash_mode="sha256")

    monkeypatch.setattr(
        resolver_module,
        "_full_hash",
        lambda _path: (_ for _ in ()).throw(AssertionError("cached model was rehashed")),
    )
    second = resolver.scan(hash_mode="sha256")

    assert first["hashed"] == 1
    assert second["hashed"] == 0
    assert second["reused_hashes"] == 1
    assert second["models"][0]["fingerprint"] == first["models"][0]["fingerprint"]


def test_sha256_scan_rehashes_replaced_file_with_same_size_and_mtime(tmp_path: Path):
    root = tmp_path / "models"
    root.mkdir()
    model = root / "wanted.bin"
    model.write_bytes(b"original")
    catalog = _write_scan_catalog(
        tmp_path / "models.json",
        [
            {
                "id": "wanted",
                "kind": "test",
                "canonical_path": model.name,
                "size": model.stat().st_size,
                "sha256": "0" * 64,
            }
        ],
    )
    database = Database(tmp_path / "state" / "models.sqlite3")
    database.initialize()
    resolver = ModelResolver(database, (root,), catalog_path=catalog)
    first = resolver.scan(hash_mode="sha256")
    original_mtime_ns = model.stat().st_mtime_ns

    replacement = root / "replacement.bin"
    replacement.write_bytes(b"replaced")
    os.utime(replacement, ns=(original_mtime_ns, original_mtime_ns))
    replacement.replace(model)
    os.utime(model, ns=(original_mtime_ns, original_mtime_ns))

    second = resolver.scan(hash_mode="sha256")

    assert first["models"][0]["fingerprint"] != second["models"][0]["fingerprint"]
    assert second["hashed"] == 1
    assert second["reused_hashes"] == 0


def test_catalog_sha256_candidates_use_bounded_parallel_workers(tmp_path: Path, monkeypatch):
    import h3studio_backend.model_resolver as resolver_module

    root = tmp_path / "models"
    root.mkdir()
    artifacts: list[dict[str, object]] = []
    for index in range(4):
        path = root / f"model-{index}.bin"
        path.write_bytes(f"model-{index}".encode("ascii"))
        artifacts.append(
            {
                "id": f"model-{index}",
                "kind": "test",
                "canonical_path": path.name,
                "size": path.stat().st_size,
                "sha256": "0" * 64,
            }
        )
    catalog = _write_scan_catalog(tmp_path / "models.json", artifacts)
    active = 0
    maximum_active = 0
    lock = threading.Lock()

    def observable_full_hash(path: Path) -> str:
        nonlocal active, maximum_active
        with lock:
            active += 1
            maximum_active = max(maximum_active, active)
        try:
            time.sleep(0.03)
            return f"sha256:{path.name.encode('ascii').hex():0<64}"[:71]
        finally:
            with lock:
                active -= 1

    monkeypatch.setattr(resolver_module, "_full_hash", observable_full_hash)
    database = Database(tmp_path / "state" / "models.sqlite3")
    database.initialize()

    report = ModelResolver(
        database,
        (root,),
        catalog_path=catalog,
        hash_workers=4,
    ).scan(hash_mode="sha256")

    assert report["hashed"] == 4
    assert report["hash_workers"] == 4
    assert maximum_active > 1
