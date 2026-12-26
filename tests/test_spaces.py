"""Tests for from-scratch Box and Discrete spaces."""

import numpy as np
import pytest

from rocket_rl.spaces import Box, Discrete


def test_box_bounded_sample_and_contains() -> None:
    box = Box(low=[0.0, -1.0], high=[1.0, 1.0], dtype=np.float32, seed=123)
    for _ in range(50):
        s = box.sample()
        assert s.shape == (2,)
        assert s.dtype == np.float32
        assert s in box
    assert np.array([0.0, -1.0], dtype=np.float32) in box
    assert np.array([1.0, 1.0], dtype=np.float32) in box
    assert np.array([-0.1, 0.0], dtype=np.float32) not in box
    assert np.array([np.nan, 0.0], dtype=np.float32) not in box
    assert np.array([0.5], dtype=np.float32) not in box


def test_box_deterministic_seeding() -> None:
    b1 = Box(low=-5.0, high=5.0, shape=(4,), seed=99)
    b2 = Box(low=-5.0, high=5.0, shape=(4,), seed=99)
    for _ in range(10):
        np.testing.assert_array_equal(b1.sample(), b2.sample())


def test_box_unbounded_and_half_bounded() -> None:
    box = Box(
        low=np.array([-np.inf, 0.0, -np.inf], dtype=np.float32),
        high=np.array([np.inf, np.inf, 2.0], dtype=np.float32),
        seed=7,
    )
    for _ in range(20):
        s = box.sample()
        assert s in box
        assert s[1] >= 0.0
        assert s[2] <= 2.0


def test_box_clip_and_invalid_bounds() -> None:
    box = Box(low=[0.0, -1.0], high=[1.0, 1.0], dtype=np.float32)
    clipped = box.clip([-2.0, 3.5])
    np.testing.assert_allclose(clipped, [0.0, 1.0])

    with pytest.raises(ValueError):
        Box(low=[2.0], high=[1.0])
    with pytest.raises(ValueError):
        Box(low=0.0, high=1.0)  # missing shape


def test_discrete_space() -> None:
    d = Discrete(5, start=2, seed=42)
    samples = [d.sample() for _ in range(100)]
    assert all(s in d for s in samples)
    assert min(samples) >= 2 and max(samples) <= 6
    assert 1 not in d
    assert 7 not in d
    assert True not in d
    assert "3" not in d

    with pytest.raises(ValueError):
        Discrete(0)
