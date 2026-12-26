"""From-scratch 2D rigid-body rocket physics engine with RK4 integration."""

from __future__ import annotations

from dataclasses import dataclass
import math
import numpy as np


@dataclass(frozen=True)
class RocketConfig:
    """Physical constants and geometry for the 2D rocket lander."""

    gravity: float = 5.0  # m/s^2 downward
    dry_mass: float = 1.0  # kg
    fuel_mass: float = 0.5  # kg when fuel == 1.0
    inertia_factor: float = 0.45  # I = inertia_factor * mass
    max_main_thrust: float = 18.0  # N (TWR ~ 2.4 full, 3.6 empty)
    max_side_torque: float = 3.2  # N*m
    side_lateral_force: float = 0.6  # N small RCS lateral push
    linear_drag: float = 0.04  # N / (m/s)
    quadratic_drag: float = 0.008  # N / (m/s)^2
    angular_drag: float = 0.18  # N*m / (rad/s)
    main_fuel_rate: float = 0.065  # fuel fraction consumed per second at full throttle
    side_fuel_rate: float = 0.015  # fuel fraction consumed per second at full side thrust
    wind_strength: float = 0.35  # max horizontal wind acceleration (m/s^2)

    # Rocket geometry in body coordinates (origin = center of mass)
    body_half_height: float = 0.85  # m (nose at +0.85, base at -0.85)
    leg_offset_x: float = 0.75  # m horizontal distance from center
    leg_offset_y: float = -1.05  # m vertical offset below center of mass

    # Arena and landing pad dimensions
    pad_half_width: float = 3.0  # m (pad spans [-3, +3] at y = 0)
    world_half_width: float = 20.0  # m
    world_max_height: float = 32.0  # m

    # Integration settings
    dt: float = 0.05  # seconds per env step
    substeps: int = 4  # RK4 substeps per env step


@dataclass
class RocketState:
    """Mutable rigid-body state of the 2D rocket."""

    x: float
    y: float
    vx: float
    vy: float
    theta: float  # radians; 0 = upright, >0 tilted CCW (left), <0 tilted CW (right)
    omega: float  # rad/s
    fuel: float  # [0.0, 1.0]

    def copy(self) -> RocketState:
        return RocketState(
            x=self.x,
            y=self.y,
            vx=self.vx,
            vy=self.vy,
            theta=self.theta,
            omega=self.omega,
            fuel=self.fuel,
        )

    def body_to_world(self, bx: float, by: float) -> tuple[float, float]:
        """Transform a point from rocket body frame to world frame."""
        c = math.cos(self.theta)
        s = math.sin(self.theta)
        wx = self.x + bx * c - by * s
        wy = self.y + bx * s + by * c
        return wx, wy

    def key_points(self, config: RocketConfig) -> dict[str, tuple[float, float]]:
        """World coordinates of landing legs, base, and nose."""
        return {
            "left_leg": self.body_to_world(-config.leg_offset_x, config.leg_offset_y),
            "right_leg": self.body_to_world(config.leg_offset_x, config.leg_offset_y),
            "base": self.body_to_world(0.0, -config.body_half_height),
            "nose": self.body_to_world(0.0, config.body_half_height),
        }


@dataclass(frozen=True)
class ContactInfo:
    """Ground contact state computed after a physics step."""

    left_leg_contact: bool
    right_leg_contact: bool
    body_contact: bool
    min_clearance: float
    on_pad: bool


class Terrain:
    """Procedural 1D heightmap with a guaranteed flat landing pad at x in [-pad, +pad]."""

    def __init__(self, pad_half_width: float = 3.0, seed: int | None = None) -> None:
        self.pad_half_width = pad_half_width
        rng = np.random.default_rng(seed)
        self._phase1 = float(rng.uniform(0.0, 2.0 * math.pi))
        self._phase2 = float(rng.uniform(0.0, 2.0 * math.pi))
        self._amp1 = float(rng.uniform(0.8, 1.8))
        self._amp2 = float(rng.uniform(0.3, 0.9))

    def height_at(self, x: float) -> float:
        """Return terrain elevation y = h(x). Exactly 0.0 on the landing pad."""
        ax = abs(x)
        if ax <= self.pad_half_width:
            return 0.0
        # Smooth ramp from 0 at pad edge to full terrain height 2m outside pad
        blend = min(1.0, (ax - self.pad_half_width) / 2.5)
        smooth_blend = blend * blend * (3.0 - 2.0 * blend)
        hill = (
            1.4
            + self._amp1 * math.sin(0.32 * x + self._phase1)
            + self._amp2 * math.cos(0.75 * x + self._phase2)
        )
        return max(0.0, smooth_blend * hill)


def wrap_angle(angle: float) -> float:
    """Wrap angle in radians into [-pi, pi]."""
    return (angle + math.pi) % (2.0 * math.pi) - math.pi


def _derivatives(
    x: float,
    y: float,
    vx: float,
    vy: float,
    theta: float,
    omega: float,
    fuel: float,
    main_throttle: float,
    side_throttle: float,
    config: RocketConfig,
    wind_accel: float,
) -> tuple[float, float, float, float, float, float, float]:
    """Compute time derivatives (dx, dy, dvx, dvy, dtheta, domega, dfuel)."""
    if fuel > 1e-9:
        u_main = main_throttle
        u_side = side_throttle
        mass = config.dry_mass + fuel * config.fuel_mass
        dfuel = -(u_main * config.main_fuel_rate + abs(u_side) * config.side_fuel_rate)
    else:
        u_main = 0.0
        u_side = 0.0
        mass = config.dry_mass
        dfuel = 0.0

    inv_mass = 1.0 / mass
    inv_inertia = inv_mass / config.inertia_factor

    sin_t = math.sin(theta)
    cos_t = math.cos(theta)

    # Main engine pushes along body +y axis: (-sin(theta), cos(theta))
    f_main = u_main * config.max_main_thrust
    f_side = u_side * config.side_lateral_force
    fx_thrust = -f_main * sin_t + f_side * cos_t
    fy_thrust = f_main * cos_t + f_side * sin_t
    torque = u_side * config.max_side_torque

    # Aerodynamic drag (linear + quadratic)
    speed = math.hypot(vx, vy)
    drag_coeff = config.linear_drag + config.quadratic_drag * speed
    fx_drag = -drag_coeff * vx
    fy_drag = -drag_coeff * vy
    torque_drag = -config.angular_drag * omega

    ax = (fx_thrust + fx_drag) * inv_mass + wind_accel
    ay = (fy_thrust + fy_drag) * inv_mass - config.gravity
    alpha = (torque + torque_drag) * inv_inertia

    return (vx, vy, ax, ay, omega, alpha, dfuel)


def compute_contacts(
    state: RocketState,
    config: RocketConfig,
    terrain: Terrain,
    contact_tol: float = 0.08,
) -> ContactInfo:
    """Evaluate terrain contact for legs, base, and nose."""
    pts = state.key_points(config)
    lx, ly = pts["left_leg"]
    rx, ry = pts["right_leg"]
    bx, by = pts["base"]
    nx, ny = pts["nose"]

    left_clear = ly - terrain.height_at(lx)
    right_clear = ry - terrain.height_at(rx)
    base_clear = by - terrain.height_at(bx)
    nose_clear = ny - terrain.height_at(nx)

    left_contact = left_clear <= contact_tol
    right_contact = right_clear <= contact_tol
    body_contact = (base_clear <= 0.0) or (nose_clear <= contact_tol)

    min_clearance = min(left_clear, right_clear, base_clear, nose_clear)
    on_pad = (
        abs(state.x) <= config.pad_half_width
        and abs(lx) <= config.pad_half_width + 0.35
        and abs(rx) <= config.pad_half_width + 0.35
    )

    return ContactInfo(
        left_leg_contact=left_contact,
        right_leg_contact=right_contact,
        body_contact=body_contact,
        min_clearance=min_clearance,
        on_pad=on_pad,
    )


def step_physics(
    state: RocketState,
    main_throttle: float,
    side_throttle: float,
    config: RocketConfig,
    terrain: Terrain,
    wind_accel: float = 0.0,
) -> tuple[RocketState, ContactInfo]:
    """Advance rigid-body state by config.dt using RK4 with sub-stepping."""
    x, y, vx, vy = state.x, state.y, state.vx, state.vy
    theta, omega, fuel = state.theta, state.omega, state.fuel
    h = config.dt / config.substeps
    half_h = 0.5 * h
    sixth_h = h / 6.0

    for _ in range(config.substeps):
        k1 = _derivatives(x, y, vx, vy, theta, omega, fuel, main_throttle, side_throttle, config, wind_accel)
        k2 = _derivatives(
            x + half_h * k1[0],
            y + half_h * k1[1],
            vx + half_h * k1[2],
            vy + half_h * k1[3],
            theta + half_h * k1[4],
            omega + half_h * k1[5],
            fuel + half_h * k1[6],
            main_throttle,
            side_throttle,
            config,
            wind_accel,
        )
        k3 = _derivatives(
            x + half_h * k2[0],
            y + half_h * k2[1],
            vx + half_h * k2[2],
            vy + half_h * k2[3],
            theta + half_h * k2[4],
            omega + half_h * k2[5],
            fuel + half_h * k2[6],
            main_throttle,
            side_throttle,
            config,
            wind_accel,
        )
        k4 = _derivatives(
            x + h * k3[0],
            y + h * k3[1],
            vx + h * k3[2],
            vy + h * k3[3],
            theta + h * k3[4],
            omega + h * k3[5],
            fuel + h * k3[6],
            main_throttle,
            side_throttle,
            config,
            wind_accel,
        )
        x += sixth_h * (k1[0] + 2.0 * k2[0] + 2.0 * k3[0] + k4[0])
        y += sixth_h * (k1[1] + 2.0 * k2[1] + 2.0 * k3[1] + k4[1])
        vx += sixth_h * (k1[2] + 2.0 * k2[2] + 2.0 * k3[2] + k4[2])
        vy += sixth_h * (k1[3] + 2.0 * k2[3] + 2.0 * k3[3] + k4[3])
        theta = wrap_angle(theta + sixth_h * (k1[4] + 2.0 * k2[4] + 2.0 * k3[4] + k4[4]))
        omega += sixth_h * (k1[5] + 2.0 * k2[5] + 2.0 * k3[5] + k4[5])
        fuel = max(0.0, min(1.0, fuel + sixth_h * (k1[6] + 2.0 * k2[6] + 2.0 * k3[6] + k4[6])))

        # Only check detailed contact when near terrain (y < 6.0m)
        if y < 6.0:
            probe = RocketState(x=x, y=y, vx=vx, vy=vy, theta=theta, omega=omega, fuel=fuel)
            contacts = compute_contacts(probe, config, terrain)
            if contacts.min_clearance <= 0.0:
                y -= contacts.min_clearance
                probe.y = y
                contacts = compute_contacts(probe, config, terrain)
                return probe, contacts

    next_state = RocketState(x=x, y=y, vx=vx, vy=vy, theta=theta, omega=omega, fuel=fuel)
    contacts = compute_contacts(next_state, config, terrain)
    return next_state, contacts
