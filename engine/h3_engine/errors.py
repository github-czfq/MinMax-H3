from __future__ import annotations

from typing import Any


class H3EngineError(RuntimeError):
    """Base error with a stable machine-readable code."""

    code = "engine_error"

    def __init__(self, message: str, *, details: dict[str, Any] | None = None) -> None:
        super().__init__(message)
        self.message = message
        self.details = details or {}

    def to_dict(self) -> dict[str, Any]:
        return {"code": self.code, "message": self.message, "details": self.details}


class RequestValidationError(H3EngineError):
    code = "invalid_generation_request"


class RuntimeUnavailableError(H3EngineError):
    code = "wangp_runtime_unavailable"


class RuntimeCompatibilityError(H3EngineError):
    code = "wangp_runtime_incompatible"


class ModelCompatibilityError(H3EngineError):
    code = "model_incompatible"


class GenerationCancelled(H3EngineError):
    code = "generation_cancelled"


class GenerationFailed(H3EngineError):
    code = "generation_failed"

