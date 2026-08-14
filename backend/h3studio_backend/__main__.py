from __future__ import annotations

import argparse
import asyncio
import json
import logging
import os
import re
import socket
import sys
import traceback
from pathlib import Path
from typing import Iterable

import uvicorn

from .app import create_app
from .config import BackendSettings


LOGGER = logging.getLogger(__name__)
LOG_FORMAT = "%(asctime)s %(levelname)s %(name)s %(message)s"
_QUERY_SECRET_PATTERN = re.compile(
    r"(?i)([?&](?:token|access[_-]?token|api[_-]?key)=)[^&\s\"']+"
)
_NAMED_SECRET_PATTERN = re.compile(
    r"(?i)((?:token|access[_-]?token|api[_-]?key)\s*[:=]\s*[\"']?)[^,&\s}\"']+"
)
_BEARER_PATTERN = re.compile(r"(?i)\bBearer\s+[A-Za-z0-9._~+/=-]+")


class _SensitiveLogFilter(logging.Filter):
    def __init__(
        self,
        *,
        secrets: Iterable[str] = (),
        path_replacements: Iterable[tuple[str, str]] = (),
    ) -> None:
        super().__init__()
        self._secrets = tuple(
            sorted({secret for secret in secrets if secret}, key=len, reverse=True)
        )
        replacements = sorted(
            ((path, replacement) for path, replacement in path_replacements if path),
            key=lambda item: len(item[0]),
            reverse=True,
        )
        self._path_patterns = tuple(
            (re.compile(re.escape(path), re.IGNORECASE), replacement)
            for path, replacement in replacements
        )

    def _redact(self, value: str) -> str:
        redacted = value
        for secret in self._secrets:
            redacted = redacted.replace(secret, "[REDACTED]")
        redacted = _QUERY_SECRET_PATTERN.sub(r"\1[REDACTED]", redacted)
        redacted = _NAMED_SECRET_PATTERN.sub(r"\1[REDACTED]", redacted)
        redacted = _BEARER_PATTERN.sub("Bearer [REDACTED]", redacted)
        for pattern, replacement in self._path_patterns:
            redacted = pattern.sub(lambda _: replacement, redacted)
        return redacted

    def filter(self, record: logging.LogRecord) -> bool:
        try:
            record.msg = self._redact(record.getMessage())
            record.args = ()
            if record.exc_info:
                record.exc_text = self._redact(
                    "".join(traceback.format_exception(*record.exc_info))
                )
        except Exception:
            record.msg = "[log record redaction failed]"
            record.args = ()
            record.exc_info = None
            record.exc_text = None
        return True


def _configure_logging(log_level: str) -> None:
    level = getattr(logging, str(log_level).upper(), logging.INFO)
    logging.basicConfig(
        level=level,
        format=LOG_FORMAT,
        stream=sys.stdout,
        force=True,
    )


def _install_log_redaction(settings: BackendSettings) -> None:
    path_replacements: list[tuple[str, str]] = []
    known_paths = (
        (settings.data_dir, "<data-root>"),
        (settings.library_dir, "<library-root>"),
        (settings.managed_model_dir, "<managed-model-root>"),
        *((path, f"<model-root-{index}>") for index, path in enumerate(settings.model_roots, start=1)),
        (settings.workspace_root, "<workspace-root>"),
        (Path.home(), "<user-home>"),
    )
    for path, replacement in known_paths:
        if path is not None:
            path_replacements.append((str(Path(path)), replacement))
    redaction_filter = _SensitiveLogFilter(
        secrets=(settings.token,),
        path_replacements=path_replacements,
    )
    handlers = list(logging.getLogger().handlers)
    for logger_name in ("uvicorn", "uvicorn.error", "uvicorn.access", "uvicorn.asgi"):
        handlers.extend(logging.getLogger(logger_name).handlers)
    for handler in dict.fromkeys(handlers):
        handler.addFilter(redaction_filter)


def _ready_message(port: int) -> str:
    # The desktop process already owns the bearer token. Never echo it into
    # console output or persistent backend logs.
    return "H3_STUDIO_READY " + json.dumps(
        {"host": "127.0.0.1", "port": port},
        separators=(",", ":"),
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="MiniMax H3 Studio local sidecar")
    parser.add_argument(
        "--port",
        type=int,
        default=int(os.getenv("H3_STUDIO_PORT", "0")),
        help="loopback port; 0 chooses an available port",
    )
    parser.add_argument("--log-level", default="info")
    args = parser.parse_args()
    _configure_logging(args.log_level)
    listener = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    listener.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    listener.bind(("127.0.0.1", args.port))
    listener.listen(2048)
    port = int(listener.getsockname()[1])
    settings = BackendSettings()
    _install_log_redaction(settings)
    LOGGER.info(
        '{"event":"backend_process_start","host":"127.0.0.1",'
        '"model_root_count":%d,"port":%d,"storage_mode":"%s"}',
        len(settings.model_roots),
        port,
        settings.storage_mode,
    )
    app = create_app(settings)
    print(_ready_message(port), flush=True)
    config = uvicorn.Config(
        app,
        host="127.0.0.1",
        port=port,
        log_level=args.log_level,
        access_log=False,
        log_config=None,
    )
    server = uvicorn.Server(config)
    try:
        asyncio.run(server.serve(sockets=[listener]))
    finally:
        listener.close()
        LOGGER.info('{"event":"backend_process_stop","port":%d}', port)


if __name__ == "__main__":
    main()
