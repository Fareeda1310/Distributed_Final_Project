"""
_shared.py
==========

Zero-copy sharing of the PageRank working set between processes on ONE machine
(``multiprocessing.shared_memory``). Internal helper, not part of the public API.

Why: with the old design the graph (two typed arrays) was pickled into every
worker, and the contribution vector (8 bytes/node) was pickled into every task of
every iteration. At 1M nodes that is ~48 MB per worker plus ``tasks x 8 MB`` per
iteration - far more than the actual arithmetic costs, which is why the parallel
modes were slower than sequential.

Now the parent copies the graph ONCE into four named shared blocks::

    off      int64   (n + 1)   CSR offsets                      (read-only for workers)
    nbr      int32   (nnz)     CSR neighbours                   (read-only for workers)
    contrib  float64 (n)       PR_old(u) / degree(u)            (parent writes, workers read)
    out      float64 (n)       PR_new, one range per worker     (workers write disjoint ranges)

and every task only carries a few numbers ``(token, n, nnz, start, end, base, damping)``.
Workers attach to the blocks by name (cached per process) and write straight into ``out``.

Synchronisation: the parent writes ``contrib`` only BETWEEN iterations (after the
previous ``pool.map`` / ``gather`` barrier returned) and reads ``out`` only AFTER the
barrier; workers only write their own disjoint ``[start, end)`` slice of ``out``. So there
is no concurrent write to the same memory and no locks are needed.

Windows: shared blocks live as long as at least one handle is open, so the parent keeps
its handles until the run is finished. Workers never ``unlink``.
"""

from __future__ import annotations

import os
import sys
import threading
import uuid
from multiprocessing import shared_memory
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

_NAMES = ("off", "nbr", "contrib", "out")


def _block_name(token: str, key: str) -> str:
    return f"{token}_{key}"


def _open_existing(name: str) -> shared_memory.SharedMemory:
    """Attach to an existing block WITHOUT registering it with the resource tracker."""
    if sys.version_info >= (3, 13):
        return shared_memory.SharedMemory(name=name, create=False, track=False)
    # Python < 3.13: attaching registers the block with the resource tracker. Spawned pool workers share
    # the parent's tracker (set semantics), so this is harmless; Windows has no tracker at all.
    shm = shared_memory.SharedMemory(name=name, create=False)
    return shm


def _views(shms: Dict[str, shared_memory.SharedMemory], n: int, nnz: int) -> Dict[str, np.ndarray]:
    return {
        "off": np.ndarray((n + 1,), dtype=np.int64, buffer=shms["off"].buf),
        "nbr": np.ndarray((nnz,), dtype=np.intc, buffer=shms["nbr"].buf),
        "contrib": np.ndarray((n,), dtype=np.float64, buffer=shms["contrib"].buf),
        "out": np.ndarray((n,), dtype=np.float64, buffer=shms["out"].buf),
    }


# --------------------------------------------------------------------------- #
# Parent side
# --------------------------------------------------------------------------- #

class SharedGraphBuffers:
    """Owns the four shared blocks for one PageRank run (create -> use -> :meth:`close`)."""

    def __init__(self, offsets, neighbors, n: int):
        self.n = int(n)
        self.nnz = len(neighbors)
        self.token = f"gapr{os.getpid():x}{uuid.uuid4().hex[:12]}"
        self._shms: Dict[str, shared_memory.SharedMemory] = {}
        sizes = {
            "off": (self.n + 1) * 8,
            "nbr": self.nnz * np.dtype(np.intc).itemsize,
            "contrib": self.n * 8,
            "out": self.n * 8,
        }
        try:
            for key in _NAMES:
                self._shms[key] = shared_memory.SharedMemory(
                    name=_block_name(self.token, key), create=True, size=max(sizes[key], 1))
            self.views = _views(self._shms, self.n, self.nnz)
            self.views["off"][:] = np.frombuffer(offsets, dtype=np.int64)
            if self.nnz:
                self.views["nbr"][:] = np.frombuffer(neighbors, dtype=np.intc)
        except BaseException:
            self.close()
            raise
        self.total_bytes = sum(sizes.values())

    def close(self) -> None:
        """Release and delete the blocks (idempotent)."""
        self.views = {}  # drop the numpy views first, otherwise ``close()`` raises BufferError
        for shm in self._shms.values():
            try:
                shm.close()
            except BufferError:  # pragma: no cover - a caller kept a view alive
                pass
            try:
                shm.unlink()
            except (FileNotFoundError, OSError):
                pass
        self._shms = {}


def shared_memory_available() -> bool:
    """True if a tiny shared block can be created in this process (some sandboxes forbid it)."""
    try:
        probe = shared_memory.SharedMemory(create=True, size=8)
    except Exception:
        return False
    try:
        probe.close()
        probe.unlink()
    except Exception:  # pragma: no cover
        pass
    return True


# --------------------------------------------------------------------------- #
# Worker side (module-level state: one run's attachments are cached per process)
# --------------------------------------------------------------------------- #

_LOCK = threading.Lock()
_ATTACHED: Dict[str, Any] = {"token": None, "shms": {}, "views": {}}


def _release_attached() -> None:
    _ATTACHED["views"] = {}
    for shm in _ATTACHED["shms"].values():
        try:
            shm.close()
        except BufferError:  # pragma: no cover
            pass
    _ATTACHED["shms"] = {}
    _ATTACHED["token"] = None


def attach(token: str, n: int, nnz: int) -> Dict[str, np.ndarray]:
    """Views of the run's shared arrays in THIS process (attaches on first use, then cached)."""
    with _LOCK:
        if _ATTACHED["token"] != token:
            _release_attached()      # a new run started: drop the previous run's mappings
            shms: Dict[str, shared_memory.SharedMemory] = {}
            try:
                for key in _NAMES:
                    shms[key] = _open_existing(_block_name(token, key))
            except FileNotFoundError as exc:
                for s in shms.values():
                    s.close()
                raise RuntimeError(
                    "Could not attach to the shared-memory graph. The workers must run on the SAME machine "
                    "as the parent (pass use_shared_memory=False for a remote Dask cluster)."
                ) from exc
            _ATTACHED["shms"] = shms
            _ATTACHED["views"] = _views(shms, n, nnz)
            _ATTACHED["token"] = token
        return _ATTACHED["views"]