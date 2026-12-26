"""Tests for RocketLanderEnv and SyncVectorEnv contracts."""

import numpy as np
import pytest

from rocket_rl import RocketLanderEnv, RocketState, SyncVectorEnv


def test_reset_and_step_contract() -> None:
    env = RocketLanderEnv()
    obs, info = env.reset(seed=7)
    assert obs in env.observation_space
    assert info["outcome"] == "ongoing"

    for _ in range(15):
        action = env.action_space.sample()
        obs, reward, terminated, truncated, info = env.step(action)
        assert obs in env.observation_space
        assert isinstance(reward, float)
        assert isinstance(terminated, bool)
        assert isinstance(truncated, bool)
        if terminated or truncated:
            break


def test_deterministic_seeding_reproduces_trajectory() -> None:
    env1 = RocketLanderEnv()
    env2 = RocketLanderEnv()

    obs1, _ = env1.reset(seed=1234)
    obs2, _ = env2.reset(seed=1234)
    np.testing.assert_array_equal(obs1, obs2)

    actions = [np.array([0.4, 0.2], dtype=np.float32), np.array([0.8, -0.3], dtype=np.float32)] * 10
    for act in actions:
        o1, r1, t1, tr1, _ = env1.step(act)
        o2, r2, t2, tr2, _ = env2.step(act)
        np.testing.assert_array_equal(o1, o2)
        assert r1 == pytest.approx(r2)
        assert t1 == t2 and tr1 == tr2
        if t1 or tr1:
            break


def test_soft_landing_reward_and_outcome() -> None:
    env = RocketLanderEnv(enable_wind=False)
    near_pad = RocketState(x=0.1, y=1.12, vx=0.0, vy=-0.3, theta=0.0, omega=0.0, fuel=0.8)
    env.reset(seed=0, options={"initial_state": near_pad})

    obs, reward, terminated, truncated, info = env.step([0.0, 0.0])
    assert obs in env.observation_space
    assert terminated is True
    assert truncated is False
    assert info["outcome"] == "landed"
    assert reward > 80.0


def test_high_speed_crash_penalty_and_outcome() -> None:
    env = RocketLanderEnv(enable_wind=False)
    crashing = RocketState(x=0.0, y=1.2, vx=0.0, vy=-8.0, theta=0.0, omega=0.0, fuel=0.5)
    env.reset(seed=0, options={"initial_state": crashing})

    _, reward, terminated, truncated, info = env.step([0.0, 0.0])
    assert terminated is True
    assert truncated is False
    assert info["outcome"] == "crashed"
    assert reward < -50.0


def test_out_of_bounds_and_timeout_and_guards() -> None:
    env = RocketLanderEnv(max_steps=3, enable_wind=False)
    with pytest.raises(RuntimeError):
        env.step([0.0, 0.0])

    # Timeout truncation
    high = RocketState(x=0.0, y=20.0, vx=0.0, vy=0.0, theta=0.0, omega=0.0, fuel=1.0)
    env.reset(seed=1, options={"initial_state": high})
    for step_idx in range(3):
        _, _, term, trunc, info = env.step([0.4, 0.0])
        if step_idx < 2:
            assert not term and not trunc
        else:
            assert not term and trunc and info["outcome"] == "timeout"

    # Stepping after episode end raises RuntimeError
    with pytest.raises(RuntimeError):
        env.step([0.0, 0.0])

    # Out of bounds
    edge = RocketState(x=19.95, y=15.0, vx=5.0, vy=0.0, theta=0.0, omega=0.0, fuel=1.0)
    env.reset(seed=2, options={"initial_state": edge})
    _, reward, term, trunc, info = env.step([0.0, 0.0])
    assert term and not trunc and info["outcome"] == "out_of_bounds" and reward < -50.0


def test_render_returns_ascii_frame() -> None:
    env = RocketLanderEnv()
    env.reset(seed=5)
    frame = env.render()
    assert isinstance(frame, str)
    assert "fuel=" in frame
    assert "====" in frame


def test_sync_vector_env_auto_resets() -> None:
    vec = SyncVectorEnv([lambda: RocketLanderEnv(max_steps=4, enable_wind=False) for _ in range(3)])
    obs, infos = vec.reset(seed=10)
    assert obs.shape == (3, 10)
    assert len(infos) == 3

    saw_reset = False
    for _ in range(6):
        actions = np.tile(np.array([0.4, 0.0], dtype=np.float32), (3, 1))
        obs, rewards, terms, truncs, infos = vec.step(actions)
        assert obs.shape == (3, 10)
        assert rewards.shape == (3,)
        if np.any(terms | truncs):
            saw_reset = True
            for i, d in enumerate(terms | truncs):
                if d:
                    assert "final_observation" in infos[i]
    assert saw_reset
    vec.close()
