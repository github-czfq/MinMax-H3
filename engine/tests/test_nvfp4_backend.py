from __future__ import annotations

import json
from types import SimpleNamespace

import pytest


torch = pytest.importorskip("torch")
pytest.importorskip("optimum.quanto")

from h3_engine.vendor_wangp_h3.shared.qtypes import nvfp4


def test_nvfp4_backend_status_is_safe_without_cuda(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(nvfp4, "_ck_cuda", None)
    monkeypatch.setattr(nvfp4, "_ck_cuda_available", False)
    monkeypatch.setattr(nvfp4, "_ck_cuda_import_error", "ModuleNotFoundError: synthetic")
    monkeypatch.setattr(nvfp4, "_NVFP4_BACKEND_REQUESTED", "auto")
    monkeypatch.setattr(nvfp4, "_NVFP4_BACKEND", "auto")
    monkeypatch.setattr(nvfp4, "_NVFP4_KERNEL_CHECKED", False)
    monkeypatch.setattr(nvfp4, "_NVFP4_KERNEL_AVAILABLE", False)
    monkeypatch.setattr(nvfp4, "_NVFP4_KERNEL_BACKEND", None)

    status = nvfp4.nvfp4_backend_status()

    assert status["configured_backend"] == "auto"
    assert status["candidate_backends"] == ["comfy", "lightx2v"]
    assert status["cuda_available"] is False
    assert status["device"] == "cpu"
    assert status["compute_capability"] is None
    assert status["kernel_available"] is False
    assert status["fallback_reason"] == "cuda_unavailable"
    assert status["backends"]["comfy"]["reason"] == "cuda_unavailable"
    assert status["backends"]["lightx2v"]["reason"] == "cuda_unavailable"
    json.dumps(status)


def test_job_metric_reset_preserves_backend_selection_and_runtime_disable(monkeypatch):
    monkeypatch.setattr(nvfp4, "_NVFP4_KERNEL_LOGGED", True)
    monkeypatch.setattr(nvfp4, "_NVFP4_FALLBACK_LOGGED", True)
    monkeypatch.setattr(nvfp4, "_NVFP4_KERNEL_AVAILABLE", False)
    monkeypatch.setattr(nvfp4, "_NVFP4_KERNEL_BACKEND", None)
    monkeypatch.setattr(nvfp4, "_ck_cuda_runtime_error", "RuntimeError: persistent")

    nvfp4.reset_nvfp4_job_metrics()

    assert nvfp4._NVFP4_KERNEL_LOGGED is False
    assert nvfp4._NVFP4_FALLBACK_LOGGED is False
    assert nvfp4._NVFP4_KERNEL_AVAILABLE is False
    assert nvfp4._NVFP4_KERNEL_BACKEND is None
    assert nvfp4._ck_cuda_runtime_error == "RuntimeError: persistent"


def test_comfy_backend_uses_registry_capabilities_and_public_nvfp4_api(monkeypatch):
    class FakeRegistry:
        @staticmethod
        def is_available(name):
            return name == "cuda"

    class FakeComfyKitchen:
        registry = FakeRegistry()

        @staticmethod
        def list_backends():
            return {
                "cuda": {
                    "available": True,
                    "disabled": False,
                    "unavailable_reason": None,
                    "capabilities": ["quantize_nvfp4", "scaled_mm_nvfp4"],
                }
            }

        @staticmethod
        def quantize_nvfp4(*_args, **_kwargs):
            raise AssertionError("capability probe must not execute kernels")

        @staticmethod
        def scaled_mm_nvfp4(*_args, **_kwargs):
            raise AssertionError("capability probe must not execute kernels")

    monkeypatch.setattr(nvfp4, "_ck_cuda", FakeComfyKitchen())
    monkeypatch.setattr(nvfp4, "_ck_cuda_available", False)
    monkeypatch.setattr(nvfp4, "_ck_cuda_import_error", None)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda _device=None: (12, 0))

    assert nvfp4._check_nvfp4_kernel_support(torch.device("cuda"), "comfy") is True
    status = nvfp4._nvfp4_backend_probe(torch.device("cuda"), "comfy")

    assert status["available"] is True
    assert status["ops_available"] is True
    assert status["backend"]["registry_available"] is True
    assert status["backend"]["interfaces_available"] is True
    assert "int8_linear" not in status["backend"]["required_capabilities"]


def test_comfy_linear_calls_public_module_api_without_torch_ops(monkeypatch):
    calls = []

    class FakeComfyKitchen:
        @staticmethod
        def quantize_nvfp4(x, scale, epsilon, pad_16x):
            calls.append(("quantize", x, scale, epsilon, pad_16x))
            rows = 16 if pad_16x else x.shape[0]
            return (
                torch.zeros((rows, x.shape[1] // 2), dtype=torch.uint8),
                torch.zeros((128, 4), dtype=torch.float8_e4m3fn),
            )

        @staticmethod
        def scaled_mm_nvfp4(a, b, **kwargs):
            calls.append(("scaled_mm", a, b, kwargs))
            return torch.zeros((a.shape[0], b.shape[0]), dtype=kwargs["out_dtype"])

    monkeypatch.setattr(nvfp4, "_ck_cuda", FakeComfyKitchen())
    monkeypatch.setattr(nvfp4, "_NVFP4_KERNEL_BACKEND", "comfy")
    monkeypatch.setattr(nvfp4, "_NVFP4_KERNEL_LOGGED", False)

    input_tensor = torch.zeros((2, 32), dtype=torch.bfloat16)
    input_scale = torch.tensor(1.0, dtype=torch.float32)
    weight_scale_2 = torch.tensor(0.5, dtype=torch.float32)
    weight = SimpleNamespace(
        _data=torch.zeros((8, 16), dtype=torch.uint8),
        _scale=torch.zeros((128, 4), dtype=torch.float8_e4m3fn),
        _input_global_scale=input_scale,
        _alpha=weight_scale_2,
        _layout=nvfp4._NVFP4_LAYOUT_TENSORCORE,
        size=lambda dim: (8, 32)[dim],
    )

    output = nvfp4._nvfp4_linear_cuda_comfy(input_tensor, weight)

    assert output.shape == (2, 8)
    kind, quant_input, quant_scale, epsilon, padded = calls[0]
    assert kind == "quantize"
    assert quant_input.shape == input_tensor.shape
    assert quant_input.data_ptr() == input_tensor.data_ptr()
    assert quant_scale.data_ptr() == input_scale.data_ptr()
    assert epsilon == 0.0
    assert padded is True
    _, quantized, packed_weight, kwargs = calls[1]
    assert quantized.shape == (16, 16)
    assert packed_weight is weight._data
    assert kwargs["tensor_scale_a"] is input_scale
    assert kwargs["tensor_scale_b"] is weight_scale_2
    assert kwargs["block_scale_b"] is weight._scale
    assert kwargs["out_dtype"] == torch.bfloat16


def test_comfy_tensorcore_guard_matches_cuda_fp4_alignment(monkeypatch):
    monkeypatch.setattr(nvfp4, "_supports_nvfp4_kernel", lambda _device: True)
    monkeypatch.setattr(nvfp4, "_NVFP4_KERNEL_BACKEND", "comfy")

    def weight_for(in_features):
        return SimpleNamespace(
            _allow_kernel=True,
            _layout=nvfp4._NVFP4_LAYOUT_TENSORCORE,
            _data=torch.zeros((8, in_features // 2), dtype=torch.uint8),
            _block_size=16,
            _input_global_scale=torch.tensor(1.0, dtype=torch.float32),
            _alpha=torch.tensor(1.0, dtype=torch.float32),
            size=lambda dim: (8, in_features)[dim],
        )

    assert nvfp4._nvfp4_can_use_kernel(torch.zeros((1, 16)), weight_for(16)) is False
    assert nvfp4._nvfp4_can_use_kernel(torch.zeros((1, 32)), weight_for(32)) is True


def test_comfy_runtime_error_is_logged_once_and_falls_back_to_pytorch(monkeypatch, capsys):
    class FakeRegistry:
        @staticmethod
        def is_available(name):
            return name == "cuda"

    class FakeComfyKitchen:
        registry = FakeRegistry()
        quantize_nvfp4 = staticmethod(lambda *_args, **_kwargs: None)
        scaled_mm_nvfp4 = staticmethod(lambda *_args, **_kwargs: None)

        @staticmethod
        def list_backends():
            return {
                "cuda": {
                    "available": True,
                    "disabled": False,
                    "unavailable_reason": None,
                    "capabilities": ["quantize_nvfp4", "scaled_mm_nvfp4"],
                }
            }

    monkeypatch.setattr(nvfp4, "_ck_cuda", FakeComfyKitchen())
    monkeypatch.setattr(nvfp4, "_ck_cuda_available", True)
    monkeypatch.setattr(nvfp4, "_ck_cuda_runtime_error", None)
    monkeypatch.setattr(nvfp4, "_ck_cuda_runtime_error_logged", False)
    monkeypatch.setattr(nvfp4, "_NVFP4_BACKEND", "comfy")
    monkeypatch.setattr(nvfp4, "_NVFP4_BACKEND_REQUESTED", "comfy")
    monkeypatch.setattr(nvfp4, "_NVFP4_KERNEL_AVAILABLE", True)
    monkeypatch.setattr(nvfp4, "_NVFP4_KERNEL_BACKEND", "comfy")
    monkeypatch.setattr(nvfp4, "_NVFP4_FALLBACK_LOGGED", False)
    monkeypatch.setattr(
        nvfp4,
        "_nvfp4_can_use_kernel",
        lambda _input, _weight: nvfp4._NVFP4_KERNEL_AVAILABLE,
    )

    calls = []

    def broken_kernel(*_args, **_kwargs):
        calls.append("kernel")
        raise RuntimeError("synthetic CUDA failure")

    monkeypatch.setattr(nvfp4, "_nvfp4_linear_cuda", broken_kernel)
    dequantized = torch.tensor([[1.0, 2.0], [3.0, 4.0]], dtype=torch.float32)
    weight = SimpleNamespace(
        dequantize=lambda dtype=None, device=None: dequantized.to(dtype=dtype, device=device),
    )
    input_tensor = torch.tensor([[2.0, -1.0]], dtype=torch.float32)

    first = nvfp4._nvfp4_linear(input_tensor, weight)
    second = nvfp4._nvfp4_linear(input_tensor, weight)

    expected = torch.nn.functional.linear(input_tensor, dequantized)
    assert torch.equal(first, expected)
    assert torch.equal(second, expected)
    assert calls == ["kernel"]
    assert nvfp4._ck_cuda_available is False
    assert nvfp4._NVFP4_KERNEL_AVAILABLE is False
    assert nvfp4._NVFP4_KERNEL_BACKEND is None
    assert nvfp4._ck_cuda_runtime_error == "RuntimeError: synthetic CUDA failure"
    assert nvfp4._nvfp4_comfy_cuda_backend_status()["reason"] == "comfy_kitchen_runtime_error"
    assert capsys.readouterr().out.count("comfy-kitchen CUDA failed") == 1
