from __future__ import annotations

import ast

import pytest
import torch

from h3_engine.runtime import bundled_runtime_root


def _source_function(path, name: str, namespace: dict[str, object]):
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    function = next(
        node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == name
    )
    module = ast.fix_missing_locations(ast.Module(body=[function], type_ignores=[]))
    exec(compile(module, str(path), "exec"), namespace)
    return namespace[name]


def _audio_checkpoint_preparer():
    path = bundled_runtime_root() / "models/minimax_h3/minimax_h3_main.py"
    return _source_function(path, "_prepare_audio_vae_state_dict", {"torch": torch})


def test_audio_vae_plain_checkpoint_weights_remain_plain():
    prepare = _audio_checkpoint_preparer()
    weight = torch.randn(4, 3, 5)
    state_dict = {
        "latents_mean": torch.zeros(2),
        "latents_std": torch.ones(2),
        "encoder.block.0.weight": weight,
    }

    prepared = prepare(state_dict)

    assert set(prepared) == {"encoder.block.0.weight"}
    assert prepared["encoder.block.0.weight"] is weight


def test_audio_vae_legacy_weight_norm_is_folded_to_plain_weight():
    prepare = _audio_checkpoint_preparer()
    weight_g = torch.rand(4, 1, 1)
    weight_v = torch.randn(4, 3, 5)

    prepared = prepare(
        {
            "encoder.block.0.weight_g": weight_g,
            "encoder.block.0.weight_v": weight_v,
        }
    )

    assert set(prepared) == {"encoder.block.0.weight"}
    torch.testing.assert_close(
        prepared["encoder.block.0.weight"],
        torch._weight_norm(weight_v, weight_g, 0),
    )


def test_audio_vae_parametrized_weight_norm_is_folded_to_plain_weight():
    prepare = _audio_checkpoint_preparer()
    weight_g = torch.rand(3, 1, 1)
    weight_v = torch.randn(3, 5, 7)

    prepared = prepare(
        {
            "decoder.conv_pre.parametrizations.weight.original0": weight_g,
            "decoder.conv_pre.parametrizations.weight.original1": weight_v,
        }
    )

    assert set(prepared) == {"decoder.conv_pre.weight"}
    torch.testing.assert_close(
        prepared["decoder.conv_pre.weight"],
        torch._weight_norm(weight_v, weight_g, 0),
    )


def test_audio_vae_plain_weight_wins_over_redundant_parametrization():
    prepare = _audio_checkpoint_preparer()
    plain = torch.randn(2, 4, 3)

    prepared = prepare(
        {
            "decoder.conv_post.weight": plain,
            "decoder.conv_post.parametrizations.weight.original0": torch.rand(2, 1, 1),
            "decoder.conv_post.parametrizations.weight.original1": torch.randn(2, 4, 3),
        }
    )

    assert set(prepared) == {"decoder.conv_post.weight"}
    assert prepared["decoder.conv_post.weight"] is plain


def test_audio_vae_rejects_incomplete_legacy_weight_norm_pair():
    prepare = _audio_checkpoint_preparer()

    with pytest.raises(ValueError, match="Incomplete legacy weight norm tensors"):
        prepare({"encoder.block.0.weight_g": torch.ones(4, 1, 1)})


def test_audio_vae_rejects_incomplete_parametrized_weight_norm_pair():
    prepare = _audio_checkpoint_preparer()

    with pytest.raises(ValueError, match="Incomplete parametrized weight norm tensors"):
        prepare({"decoder.conv_pre.parametrizations.weight.original1": torch.ones(4, 2, 3)})


def test_audio_vae_model_uses_plain_convolutions_for_comfyui_checkpoint():
    path = bundled_runtime_root() / "models/minimax_h3/components/audio_autoencoder.py"
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))

    assert not any(
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id == "weight_norm"
        for node in ast.walk(tree)
    )

    conv_factory = _source_function(path, "_conv1d", {"nn": torch.nn})
    assert isinstance(conv_factory(3, 4, kernel_size=3), torch.nn.Conv1d)
