"""From-scratch 2D Rocket Lander reinforcement learning environment."""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from .env import Env
from .physics import ContactInfo, RocketConfig, RocketState, Terrain, compute_contacts, step_physics
from .spaces import Box


class RocketLanderEnv(Env):
    """Continuous-control 2D Rocket Lander environment built 100% from scratch.

    Observation (10-D float32):
        0: x / world_half_width
        1: y / 25.0
        2: vx / 15.0
        3: vy / 15.0
        4: sin(theta)
        5: cos(theta)
        6: omega / 5.0
        7: fuel in [0, 1]
        8: left_leg_contact (0.0 or 1.0)
        9: right_leg_contact (0.0 or 1.0)

    Action (2-D float32):
        0: main_throttle in [0.0, 1.0]
        1: side_throttle in [-1.0, 1.0]
    """

    def __init__(
        self,
        config: RocketConfig | None = None,
        max_steps: int = 300,
        enable_wind: bool = True,
        render_mode: str | None = None,
    ) -> None:
        super().__init__()
        self.config = config if config is not None else RocketConfig()
        self.max_steps = int(max_steps)
        self.enable_wind = bool(enable_wind)
        self.render_mode = render_mode

        obs_low = np.array(
            [-1.5, -0.5, -3.0, -3.0, -1.0, -1.0, -3.0, 0.0, 0.0, 0.0],
            dtype=np.float32,
        )
        obs_high = np.array(
            [1.5, 1.5, 3.0, 3.0, 1.0, 1.0, 3.0, 1.0, 1.0, 1.0],
            dtype=np.float32,
        )
        self.observation_space = Box(low=obs_low, high=obs_high, dtype=np.float32)
        self.action_space = Box(
            low=np.array([0.0, -1.0], dtype=np.float32),
            high=np.array([1.0, 1.0], dtype=np.float32),
            dtype=np.float32,
        )

        self.terrain = Terrain(pad_half_width=self.config.pad_half_width, seed=0)
        self.state: RocketState | None = None
        self.contacts: ContactInfo | None = None
        self.step_count: int = 0
        self.wind_accel: float = 0.0
        self._prev_potential: float = 0.0
        self._last_action: np.ndarray = np.zeros(2, dtype=np.float32)
        self._done: bool = True

    def _compute_potential(self, state: RocketState) -> float:
        """Potential function Phi(s) for dense potential-based reward shaping."""
        dist = math.hypot(state.x / 6.0, state.y / 12.0)
        speed = math.hypot(state.vx / 6.0, state.vy / 6.0)
        tilt = abs(state.theta)
        spin = abs(state.omega) / 4.0
        return -45.0 * dist - 22.0 * speed - 18.0 * tilt - 6.0 * spin

    def _get_obs(self, state: RocketState, contacts: ContactInfo) -> np.ndarray:
        obs = np.array(
            [
                state.x / self.config.world_half_width,
                state.y / 25.0,
                state.vx / 15.0,
                state.vy / 15.0,
                math.sin(state.theta),
                math.cos(state.theta),
                state.omega / 5.0,
                state.fuel,
                1.0 if contacts.left_leg_contact else 0.0,
                1.0 if contacts.right_leg_contact else 0.0,
            ],
            dtype=np.float32,
        )
        return self.observation_space.clip(obs)

    def reset(
        self,
        *,
        seed: int | None = None,
        options: dict[str, Any] | None = None,
    ) -> tuple[np.ndarray, dict[str, Any]]:
        self._seed_rng(seed)
        opts = options or {}

        terrain_seed = int(self._rng.integers(0, 2**31 - 1))
        self.terrain = Terrain(pad_half_width=self.config.pad_half_width, seed=terrain_seed)

        if "initial_state" in opts:
            self.state = opts["initial_state"].copy()
        else:
            x = float(self._rng.uniform(-6.0, 6.0))
            y = float(self._rng.uniform(16.0, 21.0))
            vx = float(self._rng.uniform(-1.5, 1.5))
            vy = float(self._rng.uniform(-1.5, 0.5))
            theta = float(self._rng.uniform(-0.22, 0.22))
            omega = float(self._rng.uniform(-0.25, 0.25))
            self.state = RocketState(
                x=x, y=y, vx=vx, vy=vy, theta=theta, omega=omega, fuel=1.0
            )

        if self.enable_wind:
            wind_scale = float(opts.get("wind_scale", 1.0))
            self.wind_accel = float(
                self._rng.uniform(-self.config.wind_strength, self.config.wind_strength) * wind_scale
            )
        else:
            self.wind_accel = 0.0

        self.contacts = compute_contacts(self.state, self.config, self.terrain)
        self.step_count = 0
        self._prev_potential = self._compute_potential(self.state)
        self._last_action = np.zeros(2, dtype=np.float32)
        self._done = False

        obs = self._get_obs(self.state, self.contacts)
        info = {
            "step": 0,
            "fuel": self.state.fuel,
            "wind_accel": self.wind_accel,
            "outcome": "ongoing",
        }
        return obs, info

    def _is_soft_touchdown(self, state: RocketState, contacts: ContactInfo) -> bool:
        """Check whether touchdown meets all soft-landing safety criteria."""
        if not contacts.on_pad:
            return False
        if contacts.body_contact:
            return False
        if not (contacts.left_leg_contact or contacts.right_leg_contact):
            return False
        return (
            abs(state.theta) <= 0.26
            and abs(state.vx) <= 1.8
            and abs(state.vy) <= 2.6
            and abs(state.omega) <= 1.2
        )

    def step(
        self,
        action: np.ndarray | list[float] | tuple[float, float],
    ) -> tuple[np.ndarray, float, bool, bool, dict[str, Any]]:
        if self.state is None or self.contacts is None:
            raise RuntimeError("Environment must be reset() before calling step().")
        if self._done:
            raise RuntimeError("Episode has ended. Call reset() before calling step().")

        act = np.asarray(action, dtype=np.float32)
        if act.shape != self.action_space.shape:
            raise ValueError(
                f"Expected action with shape {self.action_space.shape}, got {act.shape}"
            )
        act = self.action_space.clip(act)
        self._last_action = act

        main_throttle = float(act[0])
        side_throttle = float(act[1])

        # Gentle wind gust perturbation
        if self.enable_wind:
            gust = float(self._rng.normal(0.0, 0.04 * self.config.wind_strength))
            self.wind_accel = float(
                np.clip(
                    self.wind_accel + gust,
                    -self.config.wind_strength,
                    self.config.wind_strength,
                )
            )

        self.state, self.contacts = step_physics(
            self.state,
            main_throttle=main_throttle,
            side_throttle=side_throttle,
            config=self.config,
            terrain=self.terrain,
            wind_accel=self.wind_accel,
        )
        self.step_count += 1

        # Potential-based dense shaping reward
        potential = self._compute_potential(self.state)
        reward = potential - self._prev_potential
        self._prev_potential = potential

        # Small fuel & step cost to encourage crisp, fuel-efficient landings
        reward -= 0.015 * main_throttle + 0.005 * abs(side_throttle) + 0.005

        terminated = False
        truncated = False
        outcome = "ongoing"

        out_of_bounds = (
            abs(self.state.x) > self.config.world_half_width
            or self.state.y > self.config.world_max_height
            or self.state.y < -2.0
        )
        any_contact = (
            self.contacts.left_leg_contact
            or self.contacts.right_leg_contact
            or self.contacts.body_contact
        )

        if out_of_bounds:
            terminated = True
            outcome = "out_of_bounds"
            reward -= 120.0
        elif any_contact:
            if self._is_soft_touchdown(self.state, self.contacts):
                terminated = True
                outcome = "landed"
                # Bonus for precision near center of pad + remaining fuel
                center_bonus = 20.0 * max(0.0, 1.0 - abs(self.state.x) / self.config.pad_half_width)
                fuel_bonus = 25.0 * self.state.fuel
                reward += 120.0 + center_bonus + fuel_bonus
            else:
                terminated = True
                outcome = "crashed"
                impact_speed = math.hypot(self.state.vx, self.state.vy)
                pad_miss = max(0.0, abs(self.state.x) - self.config.pad_half_width)
                reward -= 30.0 + 10.0 * impact_speed + 6.0 * pad_miss + 20.0 * abs(self.state.theta)
        elif self.step_count >= self.max_steps:
            truncated = True
            outcome = "timeout"
            reward -= 25.0

        self._done = terminated or truncated

        obs = self._get_obs(self.state, self.contacts)
        info = {
            "step": self.step_count,
            "x": self.state.x,
            "y": self.state.y,
            "vx": self.state.vx,
            "vy": self.state.vy,
            "theta": self.state.theta,
            "omega": self.state.omega,
            "fuel": self.state.fuel,
            "on_pad": self.contacts.on_pad,
            "left_leg_contact": self.contacts.left_leg_contact,
            "right_leg_contact": self.contacts.right_leg_contact,
            "outcome": outcome,
        }
        return obs, float(reward), terminated, truncated, info

    def render(self, width: int = 61, height: int = 22) -> str:
        """Render the 2D arena, terrain, landing pad, and rocket as ASCII art."""
        if self.state is None:
            return "<RocketLanderEnv: not reset>"

        grid = [[" " for _ in range(width)] for _ in range(height)]
        w_half = self.config.world_half_width
        y_max = 26.0

        def world_to_grid(wx: float, wy: float) -> tuple[int, int]:
            col = int(round((wx + w_half) / (2.0 * w_half) * (width - 1)))
            row = int(round((1.0 - wy / y_max) * (height - 1)))
            return max(0, min(width - 1, col)), max(0, min(height - 1, row))

        # Draw terrain & landing pad
        for col in range(width):
            wx = -w_half + (col / (width - 1)) * (2.0 * w_half)
            ty = self.terrain.height_at(wx)
            _, trow = world_to_grid(wx, ty)
            is_pad = abs(wx) <= self.config.pad_half_width
            grid[trow][col] = "=" if is_pad else "^"
            for r in range(trow + 1, height):
                grid[r][col] = "#" if not is_pad else "."

        # Draw rocket
        rc, rr = world_to_grid(self.state.x, self.state.y)
        if self.state.theta > 0.2:
            glyph = "\\"
        elif self.state.theta < -0.2:
            glyph = "/"
        else:
            glyph = "A"
        grid[rr][rc] = glyph

        # Draw exhaust plume if firing main thruster
        if self._last_action[0] > 0.15 and self.state.fuel > 0.0 and rr + 1 < height:
            grid[rr + 1][rc] = "*" if self._last_action[0] > 0.55 else "."

        lines = ["".join(row) for row in grid]
        hud = (
            f"step={self.step_count:3d} | x={self.state.x:+5.2f}m y={self.state.y:5.2f}m | "
            f"vx={self.state.vx:+5.2f} vy={self.state.vy:+5.2f} | "
            f"theta={math.degrees(self.state.theta):+5.1f}deg | fuel={self.state.fuel*100:5.1f}%"
        )
        border = "+" + "-" * width + "+"
        frame = "\n".join([border, *[f"|{line}|" for line in lines], border, hud])
        if self.render_mode == "ansi":
            return frame
        return frame
