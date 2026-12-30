"""ctypes bindings for the native C11 Prefix-Trie and Backward DP kernel."""

from __future__ import annotations

import ctypes
import os
import sys
from pathlib import Path


def _find_library() -> Path | None:
    here = Path(__file__).resolve().parent
    if sys.platform == "win32":
        names = ("atom_dp.dll",)
    elif sys.platform == "darwin":
        names = ("libatom_dp.dylib", "atom_dp.dylib")
    else:
        names = ("libatom_dp.so", "atom_dp.so")

    for name in names:
        candidate = here / name
        if candidate.exists():
            return candidate
    return None


_LIB = None
_LIB_PATH = None if os.environ.get("ATOM_FORCE_PYTHON") == "1" else _find_library()
if _LIB_PATH is not None:
    try:
        _LIB = ctypes.CDLL(str(_LIB_PATH))
        _LIB.atom_trie_create.argtypes = [ctypes.c_size_t]
        _LIB.atom_trie_create.restype = ctypes.c_void_p

        _LIB.atom_trie_free.argtypes = [ctypes.c_void_p]
        _LIB.atom_trie_free.restype = None

        _LIB.atom_trie_insert.argtypes = [
            ctypes.c_void_p,
            ctypes.c_char_p,
            ctypes.c_size_t,
            ctypes.c_int32,
            ctypes.c_double,
        ]
        _LIB.atom_trie_insert.restype = ctypes.c_int

        _LIB.atom_trie_segment.argtypes = [
            ctypes.c_void_p,
            ctypes.c_char_p,
            ctypes.c_size_t,
            ctypes.c_int,
            ctypes.POINTER(ctypes.c_int32),
        ]
        _LIB.atom_trie_segment.restype = ctypes.c_int32

        _LIB.atom_trie_segment_batch.argtypes = [
            ctypes.c_void_p,
            ctypes.c_char_p,
            ctypes.POINTER(ctypes.c_int32),
            ctypes.c_size_t,
            ctypes.c_int,
            ctypes.POINTER(ctypes.c_int32),
        ]
        _LIB.atom_trie_segment_batch.restype = ctypes.c_int64

        _LIB.atom_trie_viterbi_counts.argtypes = [
            ctypes.c_void_p,
            ctypes.c_char_p,
            ctypes.POINTER(ctypes.c_int32),
            ctypes.POINTER(ctypes.c_int64),
            ctypes.c_size_t,
            ctypes.POINTER(ctypes.c_double),
            ctypes.c_size_t,
        ]
        _LIB.atom_trie_viterbi_counts.restype = ctypes.c_int
    except OSError:
        _LIB = None

NATIVE_AVAILABLE: bool = _LIB is not None


def is_native_available() -> bool:
    """Return True if the compiled native C11 backend is loaded and active."""
    return _LIB is not None and os.environ.get("ATOM_FORCE_PYTHON") != "1"


class NativeTrie:
    """Wrapper around the C11 AtomTrie for fast DP segmentation."""

    def __init__(self, initial_capacity: int = 2048) -> None:
        if _LIB is None:
            raise RuntimeError("Native atom_dp library is not available.")
        self._ptr = _LIB.atom_trie_create(initial_capacity)
        if not self._ptr:
            raise MemoryError("Failed to allocate native AtomTrie.")
        self._buf_cap = 2048
        self._out_buf = (ctypes.c_int32 * self._buf_cap)()

    def __del__(self) -> None:
        ptr = getattr(self, "_ptr", None)
        if ptr and _LIB is not None:
            _LIB.atom_trie_free(ptr)
            self._ptr = None

    def insert(self, piece: bytes, token_id: int, cost: float) -> None:
        rc = _LIB.atom_trie_insert(self._ptr, piece, len(piece), token_id, cost)  # type: ignore[union-attr]
        if rc != 0:
            raise MemoryError("Failed to insert piece into native AtomTrie.")

    def segment(self, data: bytes, longest_first: bool = True) -> list[int]:
        n = len(data)
        if n == 0:
            return []
        if n > self._buf_cap:
            self._buf_cap = max(n, self._buf_cap * 2)
            self._out_buf = (ctypes.c_int32 * self._buf_cap)()
        out_len = _LIB.atom_trie_segment(  # type: ignore[union-attr]
            self._ptr,
            data,
            n,
            1 if longest_first else 0,
            self._out_buf,
        )
        if out_len < 0:
            raise MemoryError("Native segmentation allocation failed.")
        return self._out_buf[:out_len]

    def segment_chunks(self, chunks: list[bytes], longest_first: bool = True) -> list[int]:
        """Segment a list of byte chunks in a single C call."""
        num_chunks = len(chunks)
        if num_chunks == 0:
            return []
        concat = b"".join(chunks)
        total_bytes = len(concat)
        if total_bytes == 0:
            return []
        if total_bytes > self._buf_cap:
            self._buf_cap = max(total_bytes, self._buf_cap * 2)
            self._out_buf = (ctypes.c_int32 * self._buf_cap)()
        lens_arr = (ctypes.c_int32 * num_chunks)(*(len(c) for c in chunks))
        out_len = _LIB.atom_trie_segment_batch(  # type: ignore[union-attr]
            self._ptr,
            concat,
            lens_arr,
            num_chunks,
            1 if longest_first else 0,
            self._out_buf,
        )
        if out_len < 0:
            raise MemoryError("Native batch segmentation allocation failed.")
        return self._out_buf[:out_len]

    def viterbi_counts(
        self,
        weighted_chunks: list[tuple[bytes, int]],
        num_tokens: int,
    ) -> list[float]:
        num_chunks = len(weighted_chunks)
        if num_chunks == 0:
            return [0.0] * num_tokens

        concat = b"".join(chunk for chunk, _ in weighted_chunks)
        lens_arr = (ctypes.c_int32 * num_chunks)(*(len(chunk) for chunk, _ in weighted_chunks))
        max_i64 = (1 << 63) - 1
        weights_arr = (ctypes.c_int64 * num_chunks)(
            *(min(max(0, w), max_i64) for _, w in weighted_chunks)
        )
        out_counts = (ctypes.c_double * num_tokens)()

        rc = _LIB.atom_trie_viterbi_counts(  # type: ignore[union-attr]
            self._ptr,
            concat,
            lens_arr,
            weights_arr,
            num_chunks,
            out_counts,
            num_tokens,
        )
        if rc != 0:
            raise RuntimeError("Native viterbi_counts failed.")
        return list(out_counts)
