"""Tests for the from-scratch pure-NumPy RL agent and trainer."""

from pathlib import Path
import numpy as np

from rocket_rl import (
    AdamOptimizer,
    EvolutionStrategiesTrainer,
    MLPPolicy,
    RocketLanderEnv,
    centered_rank_transform,
)


def test_mlp_policy_bounds_and_param_roundtrip(tmp_path: Path) -> None:
    low = np.array([0.0, -1.0], dtype=np.float32)
    high = np.array([1.0, 1.0], dtype=np.float32)
    policy = MLPPolicy(obs_dim=10, act_dim=2, hidden_dim=16, action_low=low, action_high=high, seed=0)

    obs = np.linspace(-1.0, 1.0, 10, dtype=np.float32)
    act = policy.act(obs)
    assert act.shape == (2,)
    assert 0.0 <= act[0] <= 1.0
    assert -1.0 <= act[1] <= 1.0

    # Flatten & restore round-trip
    params = policy.get_params()
    assert params.shape == (policy.num_params,)
    policy.set_params(params * 0.5)
    act_half = policy.act(obs)
    policy.set_params(params)
    np.testing.assert_allclose(policy.act(obs), act)
    assert not np.allclose(act_half, act)

    # Disk save & load round-trip
    ckpt = tmp_path / "policy.npz"
    policy.save(ckpt)
    loaded = MLPPolicy.load(ckpt)
    np.testing.assert_allclose(loaded.act(obs), act)


def test_adam_optimizer_maximizes_quadratic() -> None:
    target = np.array([3.0, -2.0, 1.5])
    x = np.zeros(3)
    opt = AdamOptimizer(3, lr=0.1)
    for _ in range(200):
        grad = -2.0 * (x - target)  # gradient of -||x - target||^2
        x = opt.step(x, grad, maximize=True)
    np.testing.assert_allclose(x, target, atol=1e-2)


def test_centered_rank_transform() -> None:
    ranked = centered_rank_transform(np.array([10.0, -5.0, 2.0, 100.0]))
    assert ranked[1] < ranked[2] < ranked[0] < ranked[3]
    assert np.isclose(np.mean(ranked), 0.0)


def test_es_trainer_smoke_run() -> None:
    env_fn = lambda: RocketLanderEnv(max_steps=80, enable_wind=False)
    env = env_fn()
    policy = MLPPolicy(
        obs_dim=env.observation_space.shape[0],
        act_dim=env.action_space.shape[0],
        hidden_dim=8,
        action_low=env.action_space.low,
        action_high=env.action_space.high,
        seed=1,
    )
    trainer = EvolutionStrategiesTrainer(
        env_fn=env_fn,
        policy=policy,
        population_size=6,
        episodes_per_eval=1,
        seed=1,
    )
    history = trainer.train(iterations=2, eval_every=1, eval_episodes=2, verbose=False)
    assert len(history) == 2
