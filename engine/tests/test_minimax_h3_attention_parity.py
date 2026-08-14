from __future__ import annotations

import importlib
import sys

import pytest
import torch

from h3_engine.runtime import bundled_runtime_root


RUNTIME_ROOT = bundled_runtime_root()


@pytest.fixture
def h3_transformer():
    root = str(RUNTIME_ROOT)
    sys.path.insert(0, root)
    try:
        yield importlib.import_module("models.minimax_h3.transformer")
    finally:
        for name in tuple(sys.modules):
            if name == "models" or name.startswith("models.") or name == "shared" or name.startswith("shared."):
                sys.modules.pop(name, None)
        try:
            sys.path.remove(root)
        except ValueError:
            pass


def test_comfy_fused_rms_rope_path_matches_direct_kernel_and_forces_dit_attention(monkeypatch, h3_transformer):
    torch.manual_seed(7)
    attention = h3_transformer.Attention(
        hidden=8,
        heads=2,
        head_dim=4,
        eps=1e-5,
        dtype=torch.float32,
        device="cpu",
    )
    attention.eval().requires_grad_(False)
    hidden = torch.randn(5, 8, dtype=torch.float32)
    angles = torch.randn(5, 2, dtype=torch.float32)
    manual_rope = h3_transformer._rope_table(angles, torch.float32)
    fused_rope = h3_transformer._comfy_rope_table(angles, torch.float32)
    captured: dict[str, object] = {}

    def capture_attention(qkv_list, **kwargs):
        captured["force_attention"] = kwargs.get("force_attention")
        query, key, value = qkv_list
        qkv_list.clear()
        return query + key + value

    monkeypatch.setattr(h3_transformer, "pay_attention", capture_attention)

    with torch.inference_mode():
        qkv = attention.qkv_proj(hidden)
        query, key, value = qkv.split(attention.heads * attention.head_dim, dim=-1)
        query = query.view(1, 5, attention.heads, attention.head_dim)
        key = key.view(1, 5, attention.heads, attention.head_dim)
        value = value.view(1, 5, attention.heads, attention.head_dim)
        kitchen = h3_transformer._load_comfy_kitchen()
        expected_q, expected_k = kitchen.rms_rope_split_half_(
            query.clone(),
            key.clone(),
            fused_rope,
            attention.q_norm.weight,
            attention.k_norm.weight,
            epsilon=attention.q_norm.eps,
            rot_dim=fused_rope.shape[-3] * 2,
        )
        expected = attention.out_proj((expected_q + expected_k + value).reshape(5, -1))

        actual = attention(
            [hidden.clone()],
            rope=manual_rope,
            fused_rope=fused_rope,
            force_attention="sage2",
        )

    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    assert captured["force_attention"] == "sage2"
    status = h3_transformer.minimax_h3_attention_backend_status()
    assert status["comfy_fused_rms_rope_requested"] is True
    assert status["comfy_fused_rms_rope_used"] is True


def test_token_refiner_attention_keeps_regular_rmsnorm_without_forced_sage(monkeypatch, h3_transformer):
    torch.manual_seed(9)
    attention = h3_transformer.Attention(
        hidden=8,
        heads=2,
        head_dim=4,
        eps=1e-5,
        dtype=torch.float32,
        device="cpu",
    )
    attention.eval().requires_grad_(False)
    captured: dict[str, object] = {}

    def capture_attention(qkv_list, **kwargs):
        captured["force_attention"] = kwargs.get("force_attention")
        query, key, value = qkv_list
        qkv_list.clear()
        captured["query"] = query.clone()
        return query + key + value

    monkeypatch.setattr(h3_transformer, "pay_attention", capture_attention)
    hidden = torch.randn(3, 8, dtype=torch.float32)
    with torch.inference_mode():
        attention([hidden])

    assert captured["force_attention"] is None
    assert torch.isfinite(captured["query"]).all()
