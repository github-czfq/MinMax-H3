from __future__ import annotations

import json
from types import SimpleNamespace

import pytest


torch = pytest.importorskip("torch")
pytest.importorskip("optimum.quanto")

from h3_engine.vendor_wangp_h3.shared.qtypes import int8_convrot


def _reset_backend_state(monkeypatch):
    monkeypatch.setattr(int8_convrot, "_COMFY_KITCHEN", None)
    monkeypatch.setattr(int8_convrot, "_COMFY_KITCHEN_IMPORT_CHECKED", True)
    monkeypatch.setattr(int8_convrot, "_COMFY_KITCHEN_IMPORT_ERROR", "ModuleNotFoundError: synthetic")
    monkeypatch.setattr(int8_convrot, "_COMFY_KITCHEN_RUNTIME_ERROR", None)
    monkeypatch.setattr(int8_convrot, "_COMFY_KITCHEN_FUSED_LOGGED", False)
    monkeypatch.setattr(int8_convrot, "_COMFY_KITCHEN_FALLBACK_LOGGED", False)
    monkeypatch.setattr(int8_convrot, "_COMFY_KITCHEN_FALLBACK_REASON", None)


def test_backend_status_is_json_safe_without_cuda_or_optional_package(monkeypatch):
    _reset_backend_state(monkeypatch)
    monkeypatch.delenv("WGP_INT8_CONVROT_BACKEND", raising=False)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)

    status = int8_convrot.int8_convrot_backend_status()

    assert status["configured_backend"] == "auto"
    assert status["selected_backend"] == "fallback"
    assert status["package_available"] is False
    assert status["fallback_reason"] == "comfy_kitchen_unavailable"
    assert status["device"] == "cpu"
    json.dumps(status)


def test_job_metric_reset_preserves_backend_errors(monkeypatch):
    _reset_backend_state(monkeypatch)
    monkeypatch.setattr(int8_convrot, "_COMFY_KITCHEN_RUNTIME_ERROR", "RuntimeError: persistent")
    monkeypatch.setattr(int8_convrot, "_COMFY_KITCHEN_FUSED_LOGGED", True)
    monkeypatch.setattr(int8_convrot, "_COMFY_KITCHEN_FALLBACK_LOGGED", True)
    monkeypatch.setattr(int8_convrot, "_COMFY_KITCHEN_FALLBACK_REASON", "previous_job")

    int8_convrot.reset_int8_convrot_job_metrics()

    assert int8_convrot._COMFY_KITCHEN_RUNTIME_ERROR == "RuntimeError: persistent"
    assert int8_convrot._COMFY_KITCHEN_IMPORT_ERROR == "ModuleNotFoundError: synthetic"
    assert int8_convrot._COMFY_KITCHEN_FUSED_LOGGED is False
    assert int8_convrot._COMFY_KITCHEN_FALLBACK_LOGGED is False
    assert int8_convrot._COMFY_KITCHEN_FALLBACK_REASON is None


def test_convert_to_quanto_preserves_fp32_convrot_scales():
    config = json.dumps({"convrot": True, "convrot_groupsize": 4}).encode("utf-8")
    state_dict = {
        "proj.weight": torch.ones((3, 4), dtype=torch.int8),
        "proj.weight_scale": torch.tensor([0.1, 0.2, 0.3], dtype=torch.float32),
        "proj.comfy_quant": torch.tensor(list(config), dtype=torch.uint8),
    }

    converted = int8_convrot.convert_to_quanto(state_dict, torch.bfloat16)

    scale = converted["state_dict"]["proj.weight._scale"]
    assert scale.dtype == torch.float32
    assert scale.shape == (3, 1)
    assert converted["state_dict"]["proj.convrot_group_size"].item() == 4


def test_quanto_fallback_view_restores_compute_dtype_without_mutating_fp32_scale():
    data = torch.tensor(
        [[1, -2, 3, 4], [-4, 2, 1, -3], [2, 2, -2, -2]],
        dtype=torch.int8,
    )
    scale = torch.tensor([[0.125], [0.25], [0.5]], dtype=torch.float32)
    qweight = int8_convrot.Int8ConvRotWeightTensor.create(
        int8_convrot._QINT8_CONVROT_QTYPE,
        0,
        data.shape,
        (4, 1),
        data,
        scale,
        compute_dtype=torch.bfloat16,
    )

    fallback = int8_convrot._quanto_fallback_weight(qweight, torch.bfloat16)

    assert qweight._scale.dtype == torch.float32
    assert fallback._scale.dtype == torch.bfloat16
    assert fallback._data.data_ptr() == qweight._data.data_ptr()

    input_tensor = torch.tensor([[1.0, -0.5, 0.25, 2.0]], dtype=torch.bfloat16)
    bias = torch.tensor([0.25, -0.5, 1.0], dtype=torch.bfloat16)
    output = torch.nn.functional.linear(input_tensor, fallback, bias)
    expected = torch.nn.functional.linear(
        input_tensor,
        (data.float() * scale).to(torch.bfloat16),
        bias,
    )
    assert output.dtype == torch.bfloat16
    assert torch.allclose(output, expected, atol=0.02, rtol=0.02)


def test_fused_call_passes_raw_weight_scale_bias_dtype_and_convrot_options(monkeypatch):
    _reset_backend_state(monkeypatch)
    calls = []
    input_tensor = torch.zeros((2, 4), dtype=torch.bfloat16)
    qweight = SimpleNamespace(
        _data=torch.ones((3, 4), dtype=torch.int8),
        _scale=torch.ones((3, 1), dtype=torch.float32),
        shape=(3, 4),
    )
    bias = torch.zeros(3, dtype=torch.bfloat16)

    class FakeComfyKitchen:
        @staticmethod
        def int8_linear(*args, **kwargs):
            calls.append((args, kwargs))
            return torch.zeros((2, 3), dtype=torch.bfloat16)

    monkeypatch.setattr(int8_convrot, "_COMFY_KITCHEN", FakeComfyKitchen())
    monkeypatch.setattr(int8_convrot, "_comfy_kitchen_compatibility", lambda *args: (True, None))

    output = int8_convrot._try_comfy_kitchen_int8_linear(input_tensor, qweight, bias, 4)

    assert output.shape == (2, 3)
    args, kwargs = calls[0]
    assert args == (input_tensor, qweight._data, qweight._scale, bias, input_tensor.dtype)
    assert kwargs == {"convrot": True, "convrot_groupsize": 4}
    assert int8_convrot._COMFY_KITCHEN_FUSED_LOGGED is True


def test_fused_runtime_error_disables_future_attempts_and_returns_fallback(monkeypatch):
    _reset_backend_state(monkeypatch)
    input_tensor = torch.zeros((2, 4), dtype=torch.float16)
    qweight = SimpleNamespace(
        _data=torch.ones((3, 4), dtype=torch.int8),
        _scale=torch.ones((3, 1), dtype=torch.float32),
        shape=(3, 4),
    )

    class BrokenComfyKitchen:
        @staticmethod
        def int8_linear(*args, **kwargs):
            raise RuntimeError("synthetic kernel failure")

    monkeypatch.setattr(int8_convrot, "_COMFY_KITCHEN", BrokenComfyKitchen())
    monkeypatch.setattr(int8_convrot, "_comfy_kitchen_compatibility", lambda *args: (True, None))

    assert int8_convrot._try_comfy_kitchen_int8_linear(input_tensor, qweight, None, 4) is None
    assert int8_convrot._COMFY_KITCHEN_RUNTIME_ERROR == "RuntimeError: synthetic kernel failure"
    assert int8_convrot._COMFY_KITCHEN_FALLBACK_LOGGED is True


def test_cpu_tensor_is_rejected_before_kernel_call(monkeypatch):
    _reset_backend_state(monkeypatch)
    monkeypatch.setattr(
        int8_convrot,
        "int8_convrot_backend_status",
        lambda device=None: {"fallback_reason": None},
    )
    input_tensor = torch.zeros((2, 4), dtype=torch.float16)
    qweight = SimpleNamespace(
        _data=torch.ones((3, 4), dtype=torch.int8),
        _scale=torch.ones((3, 1), dtype=torch.float32),
        shape=(3, 4),
    )

    compatible, reason = int8_convrot._comfy_kitchen_compatibility(input_tensor, qweight, None, 4)

    assert compatible is False
    assert reason == "input_not_cuda"


def test_logical_requantization_matches_comfy_kitchen_layout():
    pytest.importorskip("comfy_kitchen")
    from comfy_kitchen.tensor.int8 import TensorWiseINT8Layout

    torch.manual_seed(7)
    base = torch.randn((8, 4), dtype=torch.bfloat16)
    qdata, params = TensorWiseINT8Layout.quantize(
        base,
        stochastic_rounding=123,
        is_weight=True,
        per_channel=True,
        convrot=True,
        convrot_groupsize=4,
    )
    qweight = int8_convrot.Int8ConvRotWeightTensor.create(
        int8_convrot._QINT8_CONVROT_QTYPE,
        0,
        base.shape,
        base.stride(),
        qdata,
        params.scale.to(torch.float32),
        compute_dtype=torch.bfloat16,
    )
    logical = qweight.dequantize_logical(4, dtype=torch.bfloat16)
    patched = logical + torch.randn_like(logical) * 0.03

    expected_data, expected_params = TensorWiseINT8Layout.quantize(
        patched.contiguous(),
        stochastic_rounding=456,
        is_weight=True,
        per_channel=True,
        convrot=True,
        convrot_groupsize=4,
    )
    merged = qweight.requantize_logical(patched, 4, stochastic_rounding=456)

    assert torch.equal(merged._data, expected_data)
    assert torch.equal(merged._scale, expected_params.scale.to(torch.float32))
    assert merged.dtype == torch.bfloat16


def test_requantized_module_keeps_native_fused_forward(monkeypatch):
    pytest.importorskip("comfy_kitchen")
    from comfy_kitchen.tensor.int8 import TensorWiseINT8Layout

    base = torch.randn((3, 4), dtype=torch.bfloat16)
    qdata, params = TensorWiseINT8Layout.quantize(
        base,
        is_weight=True,
        per_channel=True,
        convrot=True,
        convrot_groupsize=4,
    )
    qweight = int8_convrot.Int8ConvRotWeightTensor.create(
        int8_convrot._QINT8_CONVROT_QTYPE,
        0,
        base.shape,
        base.stride(),
        qdata,
        params.scale.to(torch.float32),
        compute_dtype=torch.bfloat16,
    )
    merged = qweight.requantize_logical(
        qweight.dequantize_logical(4, dtype=torch.bfloat16),
        4,
        stochastic_rounding=99,
    )
    module = int8_convrot.QLinearInt8ConvRot(
        4,
        3,
        bias=False,
        dtype=torch.bfloat16,
        weights=int8_convrot._QINT8_CONVROT_QTYPE,
        activations=None,
        optimizer=None,
        quantize_input=True,
    )
    module.weight = torch.nn.Parameter(merged, requires_grad=False)
    module._convrot_group_size = 4
    calls = []

    def fused(input_tensor, weight, bias, group_size):
        calls.append((weight, group_size))
        return torch.zeros((*input_tensor.shape[:-1], 3), dtype=input_tensor.dtype)

    monkeypatch.setattr(int8_convrot, "_try_comfy_kitchen_int8_linear", fused)
    output = module(torch.ones((2, 4), dtype=torch.bfloat16))

    assert output.shape == (2, 3)
    assert calls == [(module.qweight, 4)]
    assert module._mm_requires_native_linear_forward is True
