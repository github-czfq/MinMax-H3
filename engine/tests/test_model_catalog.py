from __future__ import annotations

import hashlib
import json
from pathlib import Path
import threading

import pytest

from h3_engine.manifest import SPEC_BY_KEY
from h3_engine.model_catalog import ModelCatalog, ModelDownloader


def write_manifest(path: Path, source: Path, payload: bytes) -> None:
    path.write_text(json.dumps({
        "manifest_version": 2,
        "models": [{
            "id": "test",
            "kind": "test",
            "canonical_path": "nested/model.bin",
            "size": len(payload),
            "sha256": hashlib.sha256(payload).hexdigest(),
            "url": source.as_uri(),
            "required_by": ["all"],
        }],
        "auxiliary": [],
        "packs": [{"id": "test-pack", "version": "1", "files": ["test"]}],
    }), encoding="utf-8")


def test_catalog_downloads_and_verifies_atomically(tmp_path):
    payload = b"pinned model payload"
    source = tmp_path / "source.bin"
    source.write_bytes(payload)
    manifest = tmp_path / "models.json"
    write_manifest(manifest, source, payload)

    catalog = ModelCatalog.load(manifest)
    selected = catalog.select(pack_id="test-pack")
    assert [item.id for item in selected] == ["test"]
    assert catalog.select(mode="t2v") == selected

    events = []
    downloader = ModelDownloader(catalog, tmp_path / "library", chunk_bytes=4)
    state = downloader.download("test", progress=events.append)
    assert state.status == "verified"
    assert state.path.read_bytes() == payload
    assert not state.path.with_suffix(".bin.part").exists()
    assert events[-1]["status"] == "verified"


@pytest.mark.parametrize(
    ("kind", "canonical_path", "expected_relative"),
    [
        ("diffusion_model", "model.safetensors", "diffusion_models/model.safetensors"),
        ("vae", "model.safetensors", "vae/model.safetensors"),
        ("turbo_lora", "model.safetensors", "loras/model.safetensors"),
        (
            "text_encoder",
            "Qwen3-VL-32B-Instruct/model.safetensors",
            "text_encoders/Qwen3-VL-32B-Instruct/model.safetensors",
        ),
        (
            "text_encoder_config",
            "Qwen3-VL-32B-Instruct/config.json",
            "text_encoders/Qwen3-VL-32B-Instruct/config.json",
        ),
    ],
)
def test_comfyui_layout_maps_artifacts_to_one_category(
    tmp_path,
    kind,
    canonical_path,
    expected_relative,
):
    payload = b"x"
    source = tmp_path / "source.bin"
    source.write_bytes(payload)
    manifest = tmp_path / "models.json"
    manifest.write_text(json.dumps({
        "models": [{
            "id": "test",
            "kind": kind,
            "canonical_path": canonical_path,
            "size": len(payload),
            "sha256": hashlib.sha256(payload).hexdigest(),
            "url": source.as_uri(),
        }],
    }), encoding="utf-8")
    catalog = ModelCatalog.load(manifest)

    target = ModelDownloader(catalog, tmp_path / "library", layout="comfyui").target_for(
        catalog.by_id["test"]
    )

    assert target == (tmp_path / "library" / Path(expected_relative)).resolve()


def test_catalog_rejects_unverified_existing_target(tmp_path):
    payload = b"expected"
    source = tmp_path / "source.bin"
    source.write_bytes(payload)
    manifest = tmp_path / "models.json"
    write_manifest(manifest, source, payload)
    catalog = ModelCatalog.load(manifest)
    downloader = ModelDownloader(catalog, tmp_path / "library")
    target = downloader.target_for(catalog.by_id["test"])
    target.parent.mkdir(parents=True)
    target.write_bytes(b"wrong")
    with pytest.raises(FileExistsError):
        downloader.download("test")


def test_catalog_accepts_a_pinned_alternate_artifact(tmp_path):
    primary = b"primary"
    alternate = b"alternate"
    manifest = tmp_path / "models.json"
    manifest.write_text(json.dumps({
        "models": [{
            "id": "test",
            "kind": "test",
            "canonical_path": "model.bin",
            "size": len(primary),
            "sha256": hashlib.sha256(primary).hexdigest(),
            "alternate_artifacts": [{
                "size": len(alternate),
                "sha256": hashlib.sha256(alternate).hexdigest(),
            }],
        }],
    }), encoding="utf-8")
    catalog = ModelCatalog.load(manifest)
    downloader = ModelDownloader(catalog, tmp_path / "library")
    target = downloader.target_for(catalog.by_id["test"])
    target.parent.mkdir(parents=True)
    target.write_bytes(alternate)

    state = downloader.inspect(catalog.by_id["test"], verify_hash=True)

    assert state.status == "verified"
    assert state.size == len(alternate)
    assert state.expected_sha256 == hashlib.sha256(alternate).hexdigest()


def test_catalog_inspection_accepts_a_pinned_alias_path(tmp_path):
    payload = b"legacy alias payload"
    manifest = tmp_path / "models.json"
    manifest.write_text(json.dumps({
        "models": [{
            "id": "test",
            "kind": "test",
            "canonical_path": "nested/model.bin",
            "aliases": ["legacy_model.bin"],
            "size": len(payload),
            "sha256": hashlib.sha256(payload).hexdigest(),
        }],
    }), encoding="utf-8")
    catalog = ModelCatalog.load(manifest)
    downloader = ModelDownloader(catalog, tmp_path / "library")
    alias = tmp_path / "library" / "legacy_model.bin"
    alias.parent.mkdir(parents=True)
    alias.write_bytes(payload)

    size_state = downloader.inspect(catalog.by_id["test"])
    verified_state = downloader.inspect(catalog.by_id["test"], verify_hash=True)

    assert size_state.status == "size_match"
    assert size_state.path == alias
    assert verified_state.status == "verified"
    assert verified_state.path == alias


def test_product_catalog_pins_all_mode_default_and_keeps_ref2va_parity_pack():
    catalog = ModelCatalog.load(Path(__file__).resolve().parents[2] / "config" / "models.json")
    spec = SPEC_BY_KEY["ref2va_full_int8"]
    artifact = catalog.by_id[spec.key]

    assert artifact.canonical_path == spec.canonical_path
    assert artifact.aliases == spec.aliases
    assert artifact.size == spec.size
    assert artifact.sha256 == spec.sha256
    assert artifact.alternate_artifacts == spec.alternate_artifacts
    assert catalog.default_pack_id == "h3-all-modes"
    expected_default_ids = [
        "ref2va_full_int8",
        "fl2va_pruned_int8",
        "video_vae",
        "audio_vae",
        "qwen_nvfp4",
        "qwen_config",
        "qwen_tokenizer",
        "qwen_tokenizer_config",
        "qwen_preprocessor_config",
        "qwen_vocab",
        "turbo_lightx2v_rank21",
        "turbo_lightx2v_ref_rank20",
        "turbo_ema_ckpt850",
        "turbo_ckpt500",
    ]
    default_pack = next(item for item in catalog.packs if item.id == catalog.default_pack_id)
    assert list(default_pack.files) == expected_default_ids
    assert {item.id for item in catalog.select(pack_id=catalog.default_pack_id)} == set(
        expected_default_ids
    )
    assert {"ref2va_pruned_int8", "fl2va_full_int8", "ckpt850_t8"}.isdisjoint(
        default_pack.files
    )
    parity_pack = next(item for item in catalog.packs if item.id == "h3-ref2va-full-parity")
    assert list(parity_pack.files) == [
        "ref2va_full_int8",
        "video_vae",
        "audio_vae",
        "qwen_nvfp4",
        "qwen_config",
        "qwen_tokenizer",
        "qwen_tokenizer_config",
        "qwen_preprocessor_config",
        "qwen_vocab",
        "turbo_lightx2v_ref_rank20",
    ]
    assert len(catalog.select(pack_id="h3-pruned")) == 13


def test_catalog_rejects_an_unknown_default_pack(tmp_path):
    payload = b"default-pack"
    source = tmp_path / "source.bin"
    source.write_bytes(payload)
    manifest = tmp_path / "models.json"
    write_manifest(manifest, source, payload)
    document = json.loads(manifest.read_text(encoding="utf-8"))
    document["default_pack_id"] = "missing-pack"
    manifest.write_text(json.dumps(document), encoding="utf-8")

    with pytest.raises(ValueError, match="unknown default model pack"):
        ModelCatalog.load(manifest)


def test_catalog_rejects_path_traversal(tmp_path):
    payload = b"x"
    manifest = tmp_path / "models.json"
    manifest.write_text(json.dumps({
        "models": [{
            "id": "bad",
            "kind": "test",
            "canonical_path": "../escape.bin",
            "size": 1,
            "sha256": hashlib.sha256(payload).hexdigest(),
            "url": (tmp_path / "source.bin").as_uri(),
        }],
    }), encoding="utf-8")
    with pytest.raises(ValueError):
        ModelCatalog.load(manifest)


def test_catalog_cancellation_does_not_retry(tmp_path):
    payload = b"cancel"
    source = tmp_path / "source.bin"
    source.write_bytes(payload)
    manifest = tmp_path / "models.json"
    write_manifest(manifest, source, payload)
    catalog = ModelCatalog.load(manifest)
    cancelled = threading.Event()
    cancelled.set()
    with pytest.raises(InterruptedError):
        ModelDownloader(catalog, tmp_path / "library", attempts=3).download(
            "test", cancel_event=cancelled
        )
