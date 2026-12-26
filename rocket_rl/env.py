"""From-scratch RL Environment base class, wrappers, and synchronous vector env."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any, Callable

import numpy as np

from .spaces import Space


class Env(ABC):
    """Base class following the standard Gymnasium reset()/step() protocol."""

    observation_space: Space
    action_space: Space

    def __init__(self) -> None:
        self._rng: np.random.Generator = np.random.default_rng()
        self._closed: bool = False

    def _seed_rng(self, seed: int | None) -> None:
        if seed is not None:
            self._rng = np.random.default_rng(seed)

    @abstractmethod
    def reset(
        self,
        *,
        seed: int | None = None,
        options: dict[str, Any] | None = None,
    ) -> tuple[np.ndarray, dict[str, Any]]:
        """Reset environment state and return (observation, info)."""

    @abstractmethod
    def step(
        self,
        action: Any,
    ) -> tuple[np.ndarray, float, bool, bool, dict[str, Any]]:
        """Advance environment by one timestep.

        Returns:
            (observation, reward, terminated, truncated, info)
        """

    def render(self) -> str | None:
        """Render the current environment state."""
        return None

    def close(self) -> None:
        """Clean up any resources."""
        self._closed = True

    def __enter__(self) -> Env:
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        self.close()


class SyncVectorEnv:
    """Synchronous vectorized environment runner built from scratch."""

    def __init__(self, env_fns: list[Callable[[], Env]]) -> None:
        if not env_fns:
            raise ValueError("env_fns must be non-empty")
        self.envs = [fn() for fn in env_fns]
        self.num_envs = len(self.envs)
        self.single_observation_space = self.envs[0].observation_space
        self.single_action_space = self.envs[0].action_space

    def reset(
        self,
        *,
        seed: int | None = None,
        options: dict[str, Any] | None = None,
    ) -> tuple[np.ndarray, list[dict[str, Any]]]:
        obs_list = []
        infos = []
        for idx, env in enumerate(self.envs):
            env_seed = None if seed is None else seed + idx
            obs, info = env.reset(seed=env_seed, options=options)
            obs_list.append(obs)
            infos.append(info)
        return np.stack(obs_list, axis=0), infos

    def step(
        self,
        actions: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, list[dict[str, Any]]]:
        obs_list = []
        rewards = np.zeros(self.num_envs, dtype=np.float32)
        terminateds = np.zeros(self.num_envs, dtype=bool)
        truncateds = np.zeros(self.num_envs, dtype=bool)
        infos: list[dict[str, Any]] = []

        for idx, (env, action) in enumerate(zip(self.envs, actions)):
            obs, reward, terminated, truncated, info = env.step(action)
            if terminated or truncated:
                info["final_observation"] = obs.copy()
                obs, _ = env.reset()
            obs_list.append(obs)
            rewards[idx] = reward
            terminateds[idx] = terminated
            truncateds[idx] = truncated
            infos.append(info)

        return np.stack(obs_list, axis=0), rewards, terminateds, truncateds, infos

    def close(self) -> None:
        for env in self.envs:
            env.close()
