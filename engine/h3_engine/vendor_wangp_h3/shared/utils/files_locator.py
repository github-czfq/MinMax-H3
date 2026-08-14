"""Read-only checkpoint lookup required by the direct H3 model factory."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Iterable


_checkpoint_roots: tuple[Path, ...] = (Path("ckpts").resolve(), Path(".").resolve())


def set_checkpoints_paths(checkpoint_paths: Iterable[str | os.PathLike[str]]) -> None:
    global _checkpoint_roots
    roots: list[Path] = []
    seen: set[str] = set()
    for value in checkpoint_paths:
        path = Path(value).expanduser().resolve()
        key = str(path).casefold()
        if key not in seen:
            seen.add(key)
            roots.append(path)
    _checkpoint_roots = tuple(roots) or (Path("ckpts").resolve(), Path(".").resolve())


def locate_file(
    file_name: str | os.PathLike[str],
    create_path_if_none: bool = False,
    error_if_none: bool = True,
    extra_paths: Iterable[str | os.PathLike[str]] | None = None,
) -> str | None:
    if create_path_if_none:
        raise ValueError("The direct H3 runtime never creates or downloads checkpoint paths")
    value = Path(file_name).expanduser()
    searched: list[str] = []
    if value.is_absolute():
        candidate = value.resolve()
        if candidate.is_file():
            return str(candidate)
        searched.append(str(candidate))
    else:
        roots = list(_checkpoint_roots)
        if extra_paths:
            roots.extend(Path(item).expanduser().resolve() for item in extra_paths)
        for root in roots:
            candidate = (root / value).resolve()
            searched.append(str(candidate))
            if candidate.is_file():
                return str(candidate)
    if error_if_none:
        raise FileNotFoundError(f"Unable to locate checkpoint file {os.fspath(file_name)!r}; searched {searched}")
    return None


__all__ = ["locate_file", "set_checkpoints_paths"]
