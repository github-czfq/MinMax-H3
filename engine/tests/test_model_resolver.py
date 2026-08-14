from __future__ import annotations

import hashlib
import json
import os
import struct
from pathlib import Path

import h3_engine.model_resolver as resolver_module
from h3_engine.manifest import AuxiliarySpec, ModelSpec, TensorSignature
from h3_engine.model_resolver import ModelResolver


def write_safetensors(
    path: Path,
    tensor_name: str = "adaln_t_table",
    *,
    dtype: str = "F32",
    shape: list[int] | None = None,
) -> None:
    shape = shape or [1]
    header = {
        tensor_name: {"dtype": dtype, "shape": shape, "data_offsets": [0, 4]},
        "__metadata__": {"format": "pt"},
    }
    raw = json.dumps(header, separators=(",", ":")).encode("utf-8")
    path.write_bytes(struct.pack("<Q", len(raw)) + raw + b"\0\0\0\0")


def spec_for(path: Path, *, aliases=()) -> ModelSpec:
    payload = path.read_bytes()
    return ModelSpec(
        key="test_model",
        role="dit",
        canonical_path="canonical.safetensors",
        size=len(payload),
        sha256=hashlib.sha256(payload).hexdigest(),
        aliases=tuple(aliases),
        required_tensor_keys=("adaln_t_table",),
    )


def verified_record(path: Path, digest: str | None = None) -> dict[str, object]:
    stat = path.stat()
    return {
        "path": str(path.resolve()),
        "size_bytes": stat.st_size,
        "modified_ns": stat.st_mtime_ns,
        "fingerprint": f"sha256:{digest or hashlib.sha256(path.read_bytes()).hexdigest()}",
        "hash_mode": "sha256",
        "error": None,
    }


def test_scan_verifies_hash_header_and_alias(tmp_path):
    model = tmp_path / "alias.safetensors"
    write_safetensors(model)
    spec = spec_for(model, aliases=(model.name,))
    resolver = ModelResolver([tmp_path], specs=[spec], hash_cache_path=tmp_path / "hashes.json")
    report = resolver.scan(hash_policy="matching")
    candidate = report.candidate_for("test_model")
    assert candidate is not None
    assert candidate.status == "verified"
    assert candidate.tensor_count == 1

    view = resolver.prepare_runtime_view(report, tmp_path / "view", required_keys=("test_model",))
    target = view.root / "canonical.safetensors"
    assert target.is_file()
    assert target.samefile(model)


def test_scan_accepts_a_pinned_alternate_artifact(tmp_path):
    model = tmp_path / "alternate.safetensors"
    write_safetensors(model)
    payload = model.read_bytes()
    spec = ModelSpec(
        key="test_model",
        role="dit",
        canonical_path="canonical.safetensors",
        size=len(payload) + 1,
        sha256="0" * 64,
        aliases=(model.name,),
        alternate_artifacts=((len(payload), hashlib.sha256(payload).hexdigest()),),
        required_tensor_keys=("adaln_t_table",),
    )

    candidate = ModelResolver([tmp_path], specs=[spec]).scan(hash_policy="matching").candidate_for("test_model")

    assert candidate is not None
    assert candidate.status == "verified"


def test_cached_hash_is_reused_for_the_same_hardlinked_model(tmp_path):
    source_root = tmp_path / "source"
    managed_root = tmp_path / "managed"
    source_root.mkdir()
    managed_root.mkdir()
    source = source_root / "source.safetensors"
    managed = managed_root / "managed.safetensors"
    write_safetensors(source)
    os.link(source, managed)
    cache_path = tmp_path / "hashes.json"
    spec = spec_for(source, aliases=(source.name, managed.name))

    first = ModelResolver([source_root], specs=[spec], hash_cache_path=cache_path)
    assert first.scan(hash_policy="matching").candidate_for("test_model").status == "verified"

    second = ModelResolver([managed_root], specs=[spec], hash_cache_path=cache_path)
    candidate = second.scan(hash_policy="cached").candidate_for("test_model")

    assert candidate is not None
    assert candidate.status == "verified"
    cached = json.loads(cache_path.read_text(encoding="utf-8"))
    assert str(managed.resolve()).casefold() in cached


def test_cached_hash_is_not_reused_for_a_different_same_size_file(tmp_path):
    source_root = tmp_path / "source"
    managed_root = tmp_path / "managed"
    source_root.mkdir()
    managed_root.mkdir()
    source = source_root / "source.safetensors"
    managed = managed_root / "managed.safetensors"
    write_safetensors(source)
    managed.write_bytes(source.read_bytes())
    managed.write_bytes(managed.read_bytes()[:-1] + b"x")
    source_stat = source.stat()
    os.utime(managed, ns=(source_stat.st_atime_ns, source_stat.st_mtime_ns))
    cache_path = tmp_path / "hashes.json"
    spec = spec_for(source, aliases=(source.name, managed.name))

    first = ModelResolver([source_root], specs=[spec], hash_cache_path=cache_path)
    assert first.scan(hash_policy="matching").candidate_for("test_model").status == "verified"

    second = ModelResolver([managed_root], specs=[spec], hash_cache_path=cache_path)
    candidate = second.scan(hash_policy="cached").candidate_for("test_model")

    assert candidate is not None
    assert candidate.status == "size_match"


def test_register_verified_hashes_persists_backend_digest_without_rehash(tmp_path, monkeypatch):
    model = tmp_path / "external" / "alias.safetensors"
    model.parent.mkdir()
    write_safetensors(model)
    spec = spec_for(model, aliases=(model.name,))
    cache_path = tmp_path / "hashes.json"
    resolver = ModelResolver([model.parent], specs=[spec], hash_cache_path=cache_path)

    result = resolver.register_verified_hashes([verified_record(model)])
    monkeypatch.setattr(
        resolver_module,
        "sha256_file",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(AssertionError("must reuse registered SHA256")),
    )
    fresh_resolver = ModelResolver([model.parent], specs=[spec], hash_cache_path=cache_path)
    candidate = fresh_resolver.scan(hash_policy="cached").candidate_for("test_model")

    assert result == {"registered": 1, "skipped": 0}
    assert candidate is not None
    assert candidate.status == "verified"
    assert candidate.sha256 == spec.sha256


def test_registered_hash_is_invalidated_when_the_same_path_is_replaced(tmp_path):
    model = tmp_path / "canonical.safetensors"
    write_safetensors(model)
    original_stat = model.stat()
    spec = spec_for(model)
    resolver = ModelResolver([tmp_path], specs=[spec], hash_cache_path=tmp_path / "hashes.json")
    assert resolver.register_verified_hashes([verified_record(model)]) == {
        "registered": 1,
        "skipped": 0,
    }

    replacement = tmp_path / "replacement.safetensors"
    replacement.write_bytes(model.read_bytes()[:-1] + b"x")
    replacement.replace(model)
    os.utime(model, ns=(original_stat.st_atime_ns, original_stat.st_mtime_ns))

    candidate = resolver.scan(hash_policy="cached").candidate_for("test_model")

    assert candidate is not None
    assert candidate.status == "size_match"


def test_register_verified_hashes_skips_malformed_or_stale_records(tmp_path):
    model = tmp_path / "model.safetensors"
    write_safetensors(model)
    valid = verified_record(model)
    missing = tmp_path / "missing.safetensors"
    invalid_records = [
        {**valid, "hash_mode": "quick"},
        {**valid, "fingerprint": "sha1:" + "0" * 40},
        {**valid, "fingerprint": "sha256:not-a-64-digit-hex-digest"},
        {**valid, "fingerprint": " " + str(valid["fingerprint"])},
        {**valid, "size_bytes": int(valid["size_bytes"]) + 1},
        {**valid, "modified_ns": int(valid["modified_ns"]) + 1},
        {**valid, "path": str(missing.resolve())},
        {**valid, "path": str(tmp_path.resolve())},
        {**valid, "error": "backend scan failed"},
    ]
    cache_path = tmp_path / "hashes.json"
    resolver = ModelResolver([tmp_path], specs=(), hash_cache_path=cache_path)

    result = resolver.register_verified_hashes([*invalid_records, valid])
    cached = json.loads(cache_path.read_text(encoding="utf-8"))

    assert result == {"registered": 1, "skipped": len(invalid_records)}
    assert list(cached) == [str(model.resolve()).casefold()]


def test_register_verified_hashes_covers_qwen_auxiliary_files(tmp_path, monkeypatch):
    root = tmp_path / "external-models"
    auxiliary_path = root / "Qwen3-VL-32B-Instruct" / "config.json"
    auxiliary_path.parent.mkdir(parents=True)
    auxiliary_path.write_bytes(b'{"model_type":"qwen3_vl"}')
    auxiliary_spec = AuxiliarySpec(
        "qwen_config",
        "Qwen3-VL-32B-Instruct/config.json",
        auxiliary_path.stat().st_size,
        hashlib.sha256(auxiliary_path.read_bytes()).hexdigest(),
    )
    monkeypatch.setattr(resolver_module, "TEXT_ENCODER_AUXILIARY", (auxiliary_spec,))
    resolver = ModelResolver(
        [root],
        specs=(),
        hash_cache_path=tmp_path / "hashes.json",
    )

    result = resolver.register_verified_hashes([verified_record(auxiliary_path)])
    auxiliary = resolver.scan(hash_policy="cached").auxiliary[0]

    assert result == {"registered": 1, "skipped": 0}
    assert auxiliary.status == "available"
    assert auxiliary.sha256 == auxiliary_spec.sha256


def test_flat_qwen_weight_and_nested_auxiliary_are_discovered_once(tmp_path, monkeypatch):
    root = tmp_path / "external-models" / "text_encoders"
    model = root / "qwen.safetensors"
    model.parent.mkdir(parents=True)
    write_safetensors(model, "model.embed_tokens.weight")
    payload = model.read_bytes()
    spec = ModelSpec(
        key="qwen",
        role="text_encoder",
        canonical_path="Qwen3-VL-32B-Instruct/qwen.safetensors",
        size=len(payload),
        sha256=hashlib.sha256(payload).hexdigest(),
        aliases=(model.name,),
    )
    auxiliary_path = root / "Qwen3-VL-32B-Instruct" / "config.json"
    auxiliary_path.parent.mkdir(parents=True)
    auxiliary_path.write_bytes(b'{"model_type":"qwen3_vl"}')
    auxiliary_spec = AuxiliarySpec(
        "qwen_config",
        "Qwen3-VL-32B-Instruct/config.json",
        auxiliary_path.stat().st_size,
        hashlib.sha256(auxiliary_path.read_bytes()).hexdigest(),
    )
    monkeypatch.setattr(resolver_module, "TEXT_ENCODER_AUXILIARY", (auxiliary_spec,))

    report = ModelResolver([root.parent], specs=(spec,)).scan(hash_policy="none")

    assert len(report.candidates) == 1
    assert report.candidate_for("qwen").path == model
    assert report.auxiliary[0].path == auxiliary_path
    assert report.auxiliary[0].status == "available"


def test_registered_digest_still_must_match_the_catalog(tmp_path):
    model = tmp_path / "canonical.safetensors"
    write_safetensors(model)
    spec = spec_for(model)
    resolver = ModelResolver([tmp_path], specs=[spec], hash_cache_path=tmp_path / "hashes.json")

    result = resolver.register_verified_hashes([verified_record(model, "0" * 64)])
    candidate = resolver.scan(hash_policy="cached").candidate_for("test_model")

    assert result == {"registered": 1, "skipped": 0}
    assert candidate is not None
    assert candidate.status == "hash_mismatch"


def test_size_mismatch_and_partial_download_are_rejected(tmp_path):
    model = tmp_path / "canonical.safetensors"
    write_safetensors(model)
    spec = spec_for(model)
    model.write_bytes(model.read_bytes() + b"x")
    (tmp_path / "canonical.safetensors.qkdownloading").write_bytes(b"partial")
    report = ModelResolver([tmp_path], specs=[spec]).scan(hash_policy="none")
    assert report.candidate_for("test_model").status == "size_mismatch"
    assert report.ignored_partial_files == 1


def test_required_tensor_key_is_checked(tmp_path):
    model = tmp_path / "canonical.safetensors"
    write_safetensors(model, "different")
    spec = spec_for(model)
    report = ModelResolver([tmp_path], specs=[spec]).scan(hash_policy="matching")
    assert report.candidate_for("test_model").status == "tensor_mismatch"


def test_required_tensor_signature_rejects_wrong_shape_and_dtype(tmp_path):
    model = tmp_path / "canonical.safetensors"
    write_safetensors(model, dtype="F16", shape=[1025, 7])
    payload = model.read_bytes()
    spec = ModelSpec(
        key="test_model",
        role="dit",
        canonical_path=model.name,
        size=len(payload),
        sha256=hashlib.sha256(payload).hexdigest(),
        required_tensor_signatures=(TensorSignature("adaln_t_table", "F32", (1025, 8)),),
    )

    candidate = ModelResolver([tmp_path], specs=[spec]).scan(hash_policy="matching").candidate_for("test_model")

    assert candidate is not None
    assert candidate.status == "tensor_mismatch"
    assert "expected F32 [1025, 8]" in candidate.message


def test_video_vae_signature_rejects_audio_vae_tensor_layout(tmp_path):
    model = tmp_path / "video-vae.safetensors"
    write_safetensors(model, "mean_proj.weight", shape=[32, 32, 1])
    payload = model.read_bytes()
    spec = ModelSpec(
        key="video_vae",
        role="video_vae",
        canonical_path=model.name,
        size=len(payload),
        sha256=hashlib.sha256(payload).hexdigest(),
        required_tensor_signatures=(
            TensorSignature("post_quant_conv.weight", "F16", (24, 24, 1, 1, 1)),
        ),
    )

    candidate = ModelResolver([tmp_path], specs=[spec]).scan(hash_policy="matching").candidate_for("video_vae")

    assert candidate is not None
    assert candidate.status == "tensor_mismatch"
    assert "missing required tensor key: post_quant_conv.weight" in candidate.message


def test_auxiliary_scan_prefers_verified_candidate_over_bad_first_root(tmp_path, monkeypatch):
    first_root = tmp_path / "first"
    second_root = tmp_path / "second"
    first = first_root / "Qwen" / "config.json"
    second = second_root / "Qwen" / "config.json"
    first.parent.mkdir(parents=True)
    second.parent.mkdir(parents=True)
    first.write_bytes(b"wrong")
    second.write_bytes(b"right")
    spec = AuxiliarySpec(
        "qwen_config",
        "Qwen/config.json",
        second.stat().st_size,
        hashlib.sha256(second.read_bytes()).hexdigest(),
    )
    monkeypatch.setattr(resolver_module, "TEXT_ENCODER_AUXILIARY", (spec,))

    report = ModelResolver(
        [first_root, second_root],
        specs=(),
        hash_cache_path=tmp_path / "hashes.json",
    ).scan(hash_policy="matching")

    auxiliary = report.auxiliary[0]
    assert auxiliary.status == "available"
    assert auxiliary.path == second
    assert auxiliary.sha256 == spec.sha256


def test_auxiliary_scan_keeps_root_order_for_equally_verified_candidates(tmp_path, monkeypatch):
    first_root = tmp_path / "first"
    second_root = tmp_path / "second"
    first = first_root / "Qwen" / "config.json"
    second = second_root / "Qwen" / "config.json"
    first.parent.mkdir(parents=True)
    second.parent.mkdir(parents=True)
    payload = b"same"
    first.write_bytes(payload)
    second.write_bytes(payload)
    spec = AuxiliarySpec(
        "qwen_config",
        "Qwen/config.json",
        len(payload),
        hashlib.sha256(payload).hexdigest(),
    )
    monkeypatch.setattr(resolver_module, "TEXT_ENCODER_AUXILIARY", (spec,))

    report = ModelResolver(
        [first_root, second_root],
        specs=(),
        hash_cache_path=tmp_path / "hashes.json",
    ).scan(hash_policy="matching")

    auxiliary = report.auxiliary[0]
    assert auxiliary.status == "available"
    assert auxiliary.path == first
    assert auxiliary.sha256 == spec.sha256
