"""From-scratch pure-NumPy RL agent (MLP Policy + Adam + Antithetic Evolution Strategies)."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import numpy as np

from .env import Env


class MLPPolicy:
    """Two-layer tanh neural network policy implemented purely in NumPy."""

    def __init__(
        self,
        obs_dim: int,
        act_dim: int,
        hidden_dim: int = 24,
        action_low: np.ndarray | None = None,
        action_high: np.ndarray | None = None,
        seed: int | None = None,
    ) -> None:
        self.obs_dim = int(obs_dim)
        self.act_dim = int(act_dim)
        self.hidden_dim = int(hidden_dim)
        self.action_low = (
            np.zeros(act_dim, dtype=np.float32)
            if action_low is None
            else np.asarray(action_low, dtype=np.float32)
        )
        self.action_high = (
            np.ones(act_dim, dtype=np.float32)
            if action_high is None
            else np.asarray(action_high, dtype=np.float32)
        )

        rng = np.random.default_rng(seed)
        # Xavier-like initialization
        w1 = rng.normal(0.0, np.sqrt(1.0 / obs_dim), size=(hidden_dim, obs_dim))
        b1 = np.zeros(hidden_dim, dtype=np.float64)
        w2 = rng.normal(0.0, 0.2 * np.sqrt(1.0 / hidden_dim), size=(act_dim, hidden_dim))
        b2 = np.zeros(act_dim, dtype=np.float64)

        self.w1 = w1.astype(np.float64)
        self.b1 = b1
        self.w2 = w2.astype(np.float64)
        self.b2 = b2

        self._shapes = [self.w1.shape, self.b1.shape, self.w2.shape, self.b2.shape]
        self._sizes = [int(np.prod(s)) for s in self._shapes]
        self.num_params = sum(self._sizes)

    def get_params(self) -> np.ndarray:
        """Flatten all weights and biases into a single 1-D vector."""
        return np.concatenate(
            [self.w1.ravel(), self.b1.ravel(), self.w2.ravel(), self.b2.ravel()]
        )

    def set_params(self, flat: np.ndarray) -> None:
        """Load weights and biases from a flat 1-D parameter vector."""
        if flat.shape != (self.num_params,):
            raise ValueError(f"Expected parameter vector of shape ({self.num_params},), got {flat.shape}")
        offset = 0
        parts = []
        for shape, size in zip(self._shapes, self._sizes):
            parts.append(flat[offset : offset + size].reshape(shape).copy())
            offset += size
        self.w1, self.b1, self.w2, self.b2 = parts

    def act(self, obs: np.ndarray) -> np.ndarray:
        """Compute deterministic continuous action in [action_low, action_high]."""
        x = np.asarray(obs, dtype=np.float64)
        h = np.tanh(self.w1 @ x + self.b1)
        raw = np.tanh(self.w2 @ h + self.b2)  # in (-1, 1)
        # Map (-1, 1) -> [action_low, action_high]
        mid = 0.5 * (self.action_low + self.action_high)
        half = 0.5 * (self.action_high - self.action_low)
        return (mid + half * raw).astype(np.float32)

    def save(self, path: str | Path) -> None:
        """Save policy architecture and weights to a .npz file."""
        np.savez(
            Path(path),
            obs_dim=self.obs_dim,
            act_dim=self.act_dim,
            hidden_dim=self.hidden_dim,
            action_low=self.action_low,
            action_high=self.action_high,
            params=self.get_params(),
        )

    @classmethod
    def load(cls, path: str | Path) -> MLPPolicy:
        """Load policy from a saved .npz file."""
        data = np.load(Path(path))
        policy = cls(
            obs_dim=int(data["obs_dim"]),
            act_dim=int(data["act_dim"]),
            hidden_dim=int(data["hidden_dim"]),
            action_low=data["action_low"],
            action_high=data["action_high"],
        )
        policy.set_params(data["params"])
        return policy


class AdamOptimizer:
    """From-scratch Adam optimizer for parameter ascent/descent in pure NumPy."""

    def __init__(
        self,
        num_params: int,
        lr: float = 0.04,
        beta1: float = 0.9,
        beta2: float = 0.999,
        eps: float = 1e-8,
    ) -> None:
        self.lr = lr
        self.beta1 = beta1
        self.beta2 = beta2
        self.eps = eps
        self.m = np.zeros(num_params, dtype=np.float64)
        self.v = np.zeros(num_params, dtype=np.float64)
        self.t = 0

    def step(self, params: np.ndarray, grad: np.ndarray, maximize: bool = True) -> np.ndarray:
        """Return updated parameter vector."""
        self.t += 1
        g = grad if maximize else -grad
        self.m = self.beta1 * self.m + (1.0 - self.beta1) * g
        self.v = self.beta2 * self.v + (1.0 - self.beta2) * (g * g)
        m_hat = self.m / (1.0 - self.beta1**self.t)
        v_hat = self.v / (1.0 - self.beta2**self.t)
        return params + self.lr * m_hat / (np.sqrt(v_hat) + self.eps)


def centered_rank_transform(returns: np.ndarray) -> np.ndarray:
    """Map raw returns to centered ranks in [-0.5, 0.5] for scale-invariant ES updates."""
    n = len(returns)
    ranks = np.empty(n, dtype=np.float64)
    ranks[np.argsort(returns)] = np.arange(n, dtype=np.float64)
    return ranks / max(1, n - 1) - 0.5


def evaluate_policy(
    env: Env,
    policy: MLPPolicy,
    seeds: list[int],
) -> dict[str, float]:
    """Run deterministic policy rollouts over the given seeds and aggregate metrics."""
    returns = []
    landed = 0
    crashed = 0
    timeouts = 0
    fuels = []
    steps_list = []

    for seed in seeds:
        obs, _ = env.reset(seed=seed)
        ep_return = 0.0
        outcome = "ongoing"
        info: dict = {}
        while True:
            action = policy.act(obs)
            obs, reward, terminated, truncated, info = env.step(action)
            ep_return += reward
            if terminated or truncated:
                outcome = info.get("outcome", "unknown")
                break
        returns.append(ep_return)
        fuels.append(float(info.get("fuel", 0.0)))
        steps_list.append(int(info.get("step", 0)))
        if outcome == "landed":
            landed += 1
        elif outcome == "timeout":
            timeouts += 1
        else:
            crashed += 1

    total = max(1, len(seeds))
    return {
        "mean_return": float(np.mean(returns)),
        "std_return": float(np.std(returns)),
        "landing_rate": landed / total,
        "crash_rate": crashed / total,
        "timeout_rate": timeouts / total,
        "mean_fuel": float(np.mean(fuels)),
        "mean_steps": float(np.mean(steps_list)),
    }


@dataclass
class TrainingStats:
    """Per-iteration log entry from EvolutionStrategiesTrainer."""

    iteration: int
    mean_return: float
    best_return: float
    landing_rate: float


class EvolutionStrategiesTrainer:
    """Antithetic Evolution Strategies (OpenAI-ES) trainer in pure NumPy.

    Uses:
      - Antithetic (mirrored) Gaussian perturbations: +eps and -eps
      - Common Random Numbers (CRN) across perturbations each generation
      - Centered rank fitness shaping for robustness against terminal reward spikes
      - Adam optimizer with L2 weight decay
    """

    def __init__(
        self,
        env_fn: Callable[[], Env],
        policy: MLPPolicy,
        population_size: int = 32,
        sigma: float = 0.12,
        lr: float = 0.05,
        weight_decay: float = 0.002,
        episodes_per_eval: int = 3,
        seed: int = 42,
    ) -> None:
        if population_size % 2 != 0:
            raise ValueError("population_size must be even for antithetic sampling")
        self.env = env_fn()
        self.policy = policy
        self.population_size = population_size
        self.sigma = sigma
        self.weight_decay = weight_decay
        self.episodes_per_eval = episodes_per_eval
        self.rng = np.random.default_rng(seed)
        self.optimizer = AdamOptimizer(policy.num_params, lr=lr)

    def _rollout_return(self, params: np.ndarray, seeds: list[int]) -> float:
        self.policy.set_params(params)
        total = 0.0
        for s in seeds:
            obs, _ = self.env.reset(seed=s)
            ep_ret = 0.0
            while True:
                action = self.policy.act(obs)
                obs, reward, terminated, truncated, _ = self.env.step(action)
                ep_ret += reward
                if terminated or truncated:
                    break
            total += ep_ret
        return total / len(seeds)

    def train(
        self,
        iterations: int = 80,
        eval_every: int = 10,
        eval_episodes: int = 20,
        verbose: bool = True,
    ) -> list[TrainingStats]:
        """Train the policy and restore the best parameters found."""
        theta = self.policy.get_params()
        half_pop = self.population_size // 2
        best_score = -float("inf")
        best_params = theta.copy()
        history: list[TrainingStats] = []
        eval_seeds = [10_000 + i for i in range(eval_episodes)]

        for it in range(1, iterations + 1):
            # Shared episode seeds for this generation (variance reduction)
            gen_seeds = [int(self.rng.integers(0, 1_000_000)) for _ in range(self.episodes_per_eval)]

            eps_half = self.rng.standard_normal((half_pop, self.policy.num_params))
            eps = np.vstack([eps_half, -eps_half])

            returns = np.empty(self.population_size, dtype=np.float64)
            for i in range(self.population_size):
                candidate = theta + self.sigma * eps[i]
                returns[i] = self._rollout_return(candidate, gen_seeds)

            shaped = centered_rank_transform(returns)
            grad = (eps.T @ shaped) / (self.population_size * self.sigma)
            grad -= self.weight_decay * theta

            theta = self.optimizer.step(theta, grad, maximize=True)
            self.policy.set_params(theta)

            if it % eval_every == 0 or it == iterations or it == 1:
                metrics = evaluate_policy(self.env, self.policy, eval_seeds)
                score = metrics["mean_return"]
                if score > best_score:
                    best_score = score
                    best_params = theta.copy()
                stat = TrainingStats(
                    iteration=it,
                    mean_return=score,
                    best_return=best_score,
                    landing_rate=metrics["landing_rate"],
                )
                history.append(stat)
                if verbose:
                    print(
                        f"Iter {it:3d}/{iterations} | "
                        f"eval_return={score:+7.2f} | "
                        f"best={best_score:+7.2f} | "
                        f"land_rate={metrics['landing_rate']*100:5.1f}% | "
                        f"fuel={metrics['mean_fuel']*100:4.1f}%",
                        flush=True,
                    )

        self.policy.set_params(best_params)
        return history
