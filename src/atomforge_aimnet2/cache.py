"""The plugin's cache of downloaded checkpoints.

Checkpoints are stored by their sha256 and checked against it after
download. Each download goes to a temporary file in the cache directory,
unique to the process, and is renamed into place only after the check, so a
reader never sees a partial or unchecked file. Parallel workers may each
download the same file; the last rename wins, with identical content.

Standard library only, so it runs on the host (tests) and in the worker.
"""

from __future__ import annotations

import hashlib
import os
import shutil
import urllib.request
from pathlib import Path

CACHE_DIR_ENV = "ATOMFORGE_AIMNET2_CACHE_DIR"
_CHUNK = 1 << 20


def cache_dir() -> Path:
    """``$ATOMFORGE_AIMNET2_CACHE_DIR``, or ``~/.atomforge/cache/aimnet2``."""
    configured = os.environ.get(CACHE_DIR_ENV)
    if configured:
        return Path(configured).expanduser().absolute()
    return Path.home() / ".atomforge" / "cache" / "aimnet2"


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(_CHUNK):
            digest.update(chunk)
    return digest.hexdigest()


def checkpoint_path(sha256: str) -> Path:
    return cache_dir() / f"{sha256}.pt"


def fetch_checkpoint(url: str, sha256: str) -> Path:
    """The checkpoint at ``url``, downloaded once into the cache and checked
    against ``sha256``. A mismatch is an error and leaves nothing behind."""
    target = checkpoint_path(sha256)
    if target.exists():
        return target
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_name(f".tmp-{os.getpid()}-{target.name}")
    try:
        request = urllib.request.Request(
            url, headers={"User-Agent": "atomforge-aimnet2"}
        )
        with (
            urllib.request.urlopen(request, timeout=600) as response,
            temporary.open("wb") as handle,
        ):
            shutil.copyfileobj(response, handle, _CHUNK)
        actual = file_sha256(temporary)
        if actual != sha256:
            raise ValueError(
                f"the checkpoint downloaded from {url} has sha256 {actual}, "
                f"not the pinned {sha256}"
            )
        os.replace(temporary, target)
    finally:
        temporary.unlink(missing_ok=True)
    return target
