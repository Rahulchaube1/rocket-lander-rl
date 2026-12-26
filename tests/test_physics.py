"""Tests for the from-scratch 2D RK4 rigid-body physics engine."""

import math
import pytest

from rocket_rl.physics import RocketConfig, RocketState, Terrain, step_physics


def test_free_fall_matches_analytical_kinematics() -> None:
    """With zero drag and zero thrust, RK4 must match y(t) = y0 - 0.5*g*t^2."""
    cfg = RocketConfig(
        gravity=5.0,
        linear_drag=0.0,
        quadratic_drag=0.0,
        angular_drag=0.0,
        dt=0.05,
        substeps=4,
    )
    terrain = Terrain(pad_half_width=3.0, seed=0)
    state = RocketState(x=0.0, y=20.0, vx=2.0, vy=0.0, theta=0.0, omega=0.0, fuel=1.0)

    steps = 20  # t = 1.0 s
    for _ in range(steps):
        state, _ = step_physics(state, 0.0, 0.0, cfg, terrain, wind_accel=0.0)

    t = steps * cfg.dt
    expected_x = 2.0 * t
    expected_y = 20.0 - 0.5 * cfg.gravity * t * t
    expected_vy = -cfg.gravity * t

    assert state.x == pytest.approx(expected_x, abs=1e-6)
    assert state.y == pytest.approx(expected_y, abs=1e-6)
    assert state.vy == pytest.approx(expected_vy, abs=1e-6)
    assert state.fuel == pytest.approx(1.0)


def test_main_thrust_accelerates_upward_and_burns_fuel() -> None:
    cfg = RocketConfig()
    terrain = Terrain(pad_half_width=3.0, seed=0)
    state = RocketState(x=0.0, y=15.0, vx=0.0, vy=0.0, theta=0.0, omega=0.0, fuel=1.0)

    next_state, _ = step_physics(state, main_throttle=1.0, side_throttle=0.0, config=cfg, terrain=terrain)
    assert next_state.vy > 0.0  # TWR > 1 so rocket climbs
    assert next_state.fuel < 1.0


def test_empty_fuel_produces_zero_thrust() -> None:
    cfg = RocketConfig(linear_drag=0.0, quadratic_drag=0.0)
    terrain = Terrain(pad_half_width=3.0, seed=0)
    s_thrust = RocketState(x=0.0, y=15.0, vx=0.0, vy=0.0, theta=0.0, omega=0.0, fuel=0.0)
    s_coast = s_thrust.copy()

    n1, _ = step_physics(s_thrust, main_throttle=1.0, side_throttle=1.0, config=cfg, terrain=terrain)
    n2, _ = step_physics(s_coast, main_throttle=0.0, side_throttle=0.0, config=cfg, terrain=terrain)

    assert n1.y == pytest.approx(n2.y, abs=1e-9)
    assert n1.vy == pytest.approx(n2.vy, abs=1e-9)
    assert n1.theta == pytest.approx(n2.theta, abs=1e-9)


def test_side_thruster_applies_torque() -> None:
    cfg = RocketConfig()
    terrain = Terrain(pad_half_width=3.0, seed=0)
    state = RocketState(x=0.0, y=15.0, vx=0.0, vy=0.0, theta=0.0, omega=0.0, fuel=1.0)

    pos_rot, _ = step_physics(state, main_throttle=0.0, side_throttle=1.0, config=cfg, terrain=terrain)
    neg_rot, _ = step_physics(state, main_throttle=0.0, side_throttle=-1.0, config=cfg, terrain=terrain)

    assert pos_rot.omega > 0.0 and pos_rot.theta > 0.0
    assert neg_rot.omega < 0.0 and neg_rot.theta < 0.0


def test_terrain_flat_landing_pad() -> None:
    terrain = Terrain(pad_half_width=3.0, seed=42)
    for x in [-3.0, -1.5, 0.0, 1.5, 3.0]:
        assert terrain.height_at(x) == 0.0
    # Outside the pad terrain stays non-negative
    for x in [-15.0, -8.0, 8.0, 15.0]:
        assert terrain.height_at(x) >= 0.0


def test_body_to_world_rotation() -> None:
    state = RocketState(x=1.0, y=2.0, vx=0.0, vy=0.0, theta=math.pi / 2.0, omega=0.0, fuel=1.0)
    wx, wy = state.body_to_world(0.0, 1.0)
    assert wx == pytest.approx(0.0, abs=1e-9)
    assert wy == pytest.approx(2.0, abs=1e-9)
