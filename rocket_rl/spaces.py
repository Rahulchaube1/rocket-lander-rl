"""From-scratch Space primitives (Box and Discrete) with deterministic NumPy RNG."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any, Sequence

import numpy as np


class Space(ABC):
    """Abstract base class for observation and action spaces."""

    def __init__(
        self,
        shape: tuple[int, ...],
        dtype: np.dtype | type,
        seed: int | None = None,
    ) -> None:
        self.shape = tuple(shape)
        self.dtype = np.dtype(dtype)
        self._rng = np.random.default_rng(seed)

    def seed(self, seed: int | None = None) -> None:
        """Reseed the space's internal random number generator."""
        self._rng = np.random.default_rng(seed)

    @abstractmethod
    def sample(self, rng: np.random.Generator | None = None) -> Any:
        """Draw a uniform random sample from the space."""

    @abstractmethod
    def contains(self, x: Any) -> bool:
        """Return True if x is a valid member of this space."""

    def __contains__(self, x: Any) -> bool:
        return self.contains(x)


class Box(Space):
    """Continuous n-dimensional hyperrectangle [low, high]."""

    def __init__(
        self,
        low: float | Sequence[float] | np.ndarray,
        high: float | Sequence[float] | np.ndarray,
        shape: tuple[int, ...] | None = None,
        dtype: np.dtype | type = np.float32,
        seed: int | None = None,
    ) -> None:
        np_dtype = np.dtype(dtype)

        if np.isscalar(low) and np.isscalar(high):
            if shape is None:
                raise ValueError("shape must be provided when low and high are scalars")
            low_arr = np.full(shape, low, dtype=np_dtype)
            high_arr = np.full(shape, high, dtype=np_dtype)
        else:
            low_arr = np.asarray(low, dtype=np_dtype)
            high_arr = np.asarray(high, dtype=np_dtype)
            if shape is not None:
                low_arr = np.broadcast_to(low_arr, shape).copy()
                high_arr = np.broadcast_to(high_arr, shape).copy()
            elif low_arr.shape != high_arr.shape:
                raise ValueError(
                    f"low shape {low_arr.shape} does not match high shape {high_arr.shape}"
                )

        if np.any(low_arr > high_arr):
            raise ValueError("All elements of low must be <= corresponding elements of high")

        self.low = low_arr
        self.high = high_arr
        self.bounded_below = np.isfinite(self.low)
        self.bounded_above = np.isfinite(self.high)
        super().__init__(shape=self.low.shape, dtype=np_dtype, seed=seed)

    def sample(self, rng: np.random.Generator | None = None) -> np.ndarray:
        gen = rng if rng is not None else self._rng
        sample = np.empty(self.shape, dtype=np.float64)

        bounded = self.bounded_below & self.bounded_above
        unbounded = ~self.bounded_below & ~self.bounded_above
        low_only = self.bounded_below & ~self.bounded_above
        high_only = ~self.bounded_below & self.bounded_above

        if np.any(bounded):
            sample[bounded] = gen.uniform(self.low[bounded], self.high[bounded])
        if np.any(unbounded):
            sample[unbounded] = gen.standard_normal(int(np.sum(unbounded)))
        if np.any(low_only):
            sample[low_only] = self.low[low_only] + gen.exponential(size=int(np.sum(low_only)))
        if np.any(high_only):
            sample[high_only] = self.high[high_only] - gen.exponential(size=int(np.sum(high_only)))

        return sample.astype(self.dtype, copy=False)

    def clip(self, x: np.ndarray | Sequence[float]) -> np.ndarray:
        """Clip an array into [low, high] and cast to space dtype."""
        arr = np.asarray(x, dtype=self.dtype)
        return np.clip(arr, self.low, self.high).astype(self.dtype, copy=False)

    def contains(self, x: Any) -> bool:
        try:
            arr = np.asarray(x)
        except Exception:
            return False
        if arr.shape != self.shape:
            return False
        if not np.issubdtype(arr.dtype, np.number):
            return False
        if np.any(np.isnan(arr)):
            return False
        return bool(np.all(arr >= self.low) and np.all(arr <= self.high))

    def __repr__(self) -> str:
        return f"Box(low={self.low.tolist()}, high={self.high.tolist()}, shape={self.shape}, dtype={self.dtype})"


class Discrete(Space):
    """Finite discrete space {start, start + 1, ..., start + n - 1}."""

    def __init__(
        self,
        n: int,
        start: int = 0,
        seed: int | None = None,
    ) -> None:
        if not isinstance(n, (int, np.integer)) or n <= 0:
            raise ValueError(f"n must be a positive integer, got {n!r}")
        self.n = int(n)
        self.start = int(start)
        super().__init__(shape=(), dtype=np.int64, seed=seed)

    def sample(self, rng: np.random.Generator | None = None) -> int:
        gen = rng if rng is not None else self._rng
        return int(gen.integers(self.start, self.start + self.n))

    def contains(self, x: Any) -> bool:
        if isinstance(x, bool):
            return False
        if isinstance(x, (int, np.integer)):
            val = int(x)
            return self.start <= val < self.start + self.n
        return False

    def __repr__(self) -> str:
        if self.start == 0:
            return f"Discrete({self.n})"
        return f"Discrete({self.n}, start={self.start})"
