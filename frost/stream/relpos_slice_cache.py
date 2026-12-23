"""Pure-numpy single-max cache for pre-transposed relative-position projections.

Exp 1D.1 caches one maximal ``P_max`` (or the 24-layer list of ``P_max`` arrays)
in ``linpos_pt`` layout ``[1, 8, 128, 2*T_max-1]`` and serves central slices for
smaller chunk geometries.  For ``T_total = past_len + E`` the exact full slice is
``P_max[..., T_max-T_total : T_max+T_total-1]``.  The rel-shift chain consumes
only the first ``M = T_total + E - 1`` columns of that full slice.

The frozen model's per-slice DynamicQuantizeLinear uses a different lattice at
``T_total`` 6 and 7, so those requests are deliberately refused: :meth:`get`
returns ``None`` and :meth:`get_with_status` returns ``direct_compute=True``.
Requests beyond ``T_max`` are refused as well.  Callers must use their original
direct-compute path for either case; this module never emulates ORT or computes a
projection itself.

Returned arrays are new C-contiguous float32 arrays, suitable for ORT feeds.  A
small geometry LRU avoids repeated copies.  Both its entry count and byte count
can be bounded; an entry larger than the byte bound is returned but not retained.
Evicting an entry only drops the cache's reference and never invalidates an array
already returned to a caller.

Counter terminology (important when comparing with :class:`LinPosCache`):

* ``hits`` / ``misses``: requests served by ``P_max`` / refused for direct compute.
* ``lru_hits`` / ``lru_misses``: reused / newly materialized contiguous slices.
* ``bytes_saved_estimate``: cumulative full-feed bytes minus used-feed bytes for
  served requests.  This is a feed-footprint estimate, not measured RSS, avoided
  prefix-compute time, or a claim that the old cache would miss on every request.

This module has no ONNX, ONNX Runtime, model, or experiment imports.
"""
from __future__ import annotations

import threading
from collections import OrderedDict
from typing import Optional, Sequence, Union

import numpy as np

MIN_BIT_EXACT_T_TOTAL = 8

ArrayOrList = Union[np.ndarray, list[np.ndarray]]


class RelPosSliceCache:
    """Serve exact ``linpos_pt`` slices from one maximal projection buffer.

    Parameters
    ----------
    P_max:
        One float32 C-contiguous array ``[1,8,128,2*T_max-1]``, or a non-empty
        sequence of such arrays (normally the 24 encoder layers).  A sequence
        input produces a list output; a single-array input produces an ndarray.
    max_entries:
        Maximum number of materialized ``(E,T_total,used)`` geometries.  Zero
        disables slice retention while still serving fresh slices from ``P_max``.
    max_cache_bytes:
        Optional byte bound for materialized slices, excluding the strong
        reference to ``P_max``.  ``None`` means no byte bound.  An oversized
        entry is returned but not inserted.
    """

    def __init__(self, P_max: Union[np.ndarray, Sequence[np.ndarray]], *,
                 max_entries: int = 4, max_cache_bytes: Optional[int] = None):
        self._single = isinstance(P_max, np.ndarray)
        raw_arrays = [P_max] if self._single else list(P_max)
        if not raw_arrays:
            raise ValueError("P_max must be an array or a non-empty sequence of arrays")
        arrays = []
        for k, arr in enumerate(raw_arrays):
            if not isinstance(arr, np.ndarray):
                raise TypeError(f"P_max[{k}] is {type(arr).__name__}, expected numpy.ndarray")
            if arr.ndim != 4 or arr.shape[:3] != (1, 8, 128):
                raise ValueError(f"P_max[{k}] must have layout [1,8,128,2*T_max-1], got {arr.shape}")
            if arr.dtype != np.float32:
                raise ValueError(f"P_max[{k}] dtype must be float32, got {arr.dtype}")
            if not arr.flags.c_contiguous:
                raise ValueError(f"P_max[{k}] must be C-contiguous")
            if arr.shape[-1] < 1 or arr.shape[-1] % 2 != 1:
                raise ValueError(f"P_max[{k}] last dimension must be positive and odd, got {arr.shape[-1]}")
            arrays.append(arr)
        self._t_max = (int(arrays[0].shape[-1]) + 1) // 2
        if any((int(a.shape[-1]) + 1) // 2 != self._t_max for a in arrays[1:]):
            raise ValueError("all P_max layers must have the same T_max")
        self._max_arrays = tuple(arrays)
        self.max_entries = max(0, int(max_entries))
        self.max_cache_bytes = None if max_cache_bytes is None else max(0, int(max_cache_bytes))
        self._cache: "OrderedDict[tuple[int, int, bool], tuple[tuple[np.ndarray, ...], int]]" = OrderedDict()
        self._lock = threading.RLock()
        self.hits = 0
        self.misses = 0
        self.direct_compute = 0
        self.lru_hits = 0
        self.lru_misses = 0
        self.materializations = 0
        self.evictions = 0
        self.uncacheable = 0
        self.bytes_saved_estimate = 0

    @property
    def T_max(self) -> int:
        return self._t_max

    @property
    def n_layers(self) -> int:
        return len(self._max_arrays)

    @property
    def max_buffer_bytes(self) -> int:
        return int(sum(a.nbytes for a in self._max_arrays))

    def _full_bytes(self, T_total: int) -> int:
        return int(sum((2 * T_total - 1) * int(np.prod(a.shape[:-1])) * a.itemsize
                       for a in self._max_arrays))

    def cache_bytes(self) -> int:
        """Bytes in retained contiguous slices (excluding ``P_max``)."""
        with self._lock:
            return int(sum(ent[1] for ent in self._cache.values()))

    def clear(self) -> None:
        """Drop retained slices, keeping ``P_max`` and cumulative counters."""
        with self._lock:
            self._cache.clear()

    @staticmethod
    def _geometry(E: int, T_total: int) -> tuple[int, int]:
        E, T_total = int(E), int(T_total)
        if E < 1:
            raise ValueError(f"E must be >= 1, got {E}")
        if T_total < E:
            raise ValueError(f"T_total={T_total} must be >= E={E} (past_len cannot be negative)")
        return E, T_total

    def get(self, E: int, T_total: int, *, used: bool = True) -> Optional[ArrayOrList]:
        """Return an exact slice, or ``None`` when direct compute is required.

        ``used=True`` returns ``M=T_total+E-1`` columns; ``used=False`` returns
        the full central ``2*T_total-1`` columns.  Invalid geometries raise
        ``ValueError``.  Valid geometries with ``T_total < 8`` or
        ``T_total > T_max`` return ``None`` and increment ``misses`` and
        ``direct_compute``.
        """
        E, T_total = self._geometry(E, T_total)
        used = bool(used)
        if T_total < MIN_BIT_EXACT_T_TOTAL or T_total > self._t_max:
            with self._lock:
                self.misses += 1
                self.direct_compute += 1
            return None
        key = (T_total, E, used)
        with self._lock:
            ent = self._cache.get(key)
            if ent is not None:
                self._cache.move_to_end(key)
                arrays, entry_bytes = ent
                self.hits += 1
                self.lru_hits += 1
                self.bytes_saved_estimate += self._full_bytes(T_total) - entry_bytes
                out: ArrayOrList = arrays[0] if self._single else list(arrays)
                return out

            start = self._t_max - T_total
            width = T_total + E - 1 if used else 2 * T_total - 1
            stop = start + width
            # Always copy: a central last-axis slice of C-contiguous P_max is
            # generally strided, while ORT CPU inputs must be C-contiguous.
            arrays = tuple(np.array(a[..., start:stop], dtype=np.float32, order="C", copy=True)
                           for a in self._max_arrays)
            entry_bytes = int(sum(a.nbytes for a in arrays))
            self.hits += 1
            self.lru_misses += 1
            self.materializations += 1
            self.bytes_saved_estimate += self._full_bytes(T_total) - entry_bytes
            retain = self.max_entries > 0 and (self.max_cache_bytes is None or entry_bytes <= self.max_cache_bytes)
            if retain:
                self._cache[key] = (arrays, entry_bytes)
                while (len(self._cache) > self.max_entries or
                       (self.max_cache_bytes is not None and self.cache_bytes() > self.max_cache_bytes)):
                    self._cache.popitem(last=False)
                    self.evictions += 1
            else:
                self.uncacheable += 1
            out = arrays[0] if self._single else list(arrays)
            return out

    def get_with_status(self, E: int, T_total: int, *, used: bool = True):
        """Return ``(slice_or_None, direct_compute_flag)`` for runner integration."""
        out = self.get(E, T_total, used=used)
        return out, out is None

    def stats(self) -> dict:
        """Return a consistent snapshot of counters, bounds, and LRU contents."""
        with self._lock:
            cache_bytes = int(sum(ent[1] for ent in self._cache.values()))
            return {
                "hits": self.hits,
                "misses": self.misses,
                "direct_compute": self.direct_compute,
                "lru_hits": self.lru_hits,
                "lru_misses": self.lru_misses,
                "materializations": self.materializations,
                "evictions": self.evictions,
                "uncacheable": self.uncacheable,
                "bytes_saved_estimate": int(self.bytes_saved_estimate),
                "entries": len(self._cache),
                "lru_keys": list(self._cache.keys()),
                "cache_bytes": cache_bytes,
                "max_buffer_bytes": self.max_buffer_bytes,
                "resident_cache_bytes_estimate": self.max_buffer_bytes + cache_bytes,
                "T_max": self.T_max,
                "n_layers": self.n_layers,
                "single_array": self._single,
                "max_entries": self.max_entries,
                "max_cache_bytes": self.max_cache_bytes,
                "min_bit_exact_T_total": MIN_BIT_EXACT_T_TOTAL,
            }
