<div align="center">

# 🚀 Rocket Lander RL — 100% From Scratch

**A complete 2D continuous-control Reinforcement Learning environment and pure-NumPy RL agent built entirely from scratch — zero `gymnasium`, zero `box2d`, zero `torch`, zero `tensorflow`.**

[![CI](https://github.com/Rahulchaube1/rocket-lander-rl/actions/workflows/ci.yml/badge.svg)](https://github.com/Rahulchaube1/rocket-lander-rl/actions/workflows/ci.yml)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://www.python.org/downloads/)
[![NumPy Only](https://img.shields.io/badge/dependencies-NumPy%20only-013243.svg)](https://numpy.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![PRs Welcome](https://img.shields.io/badge/PRs-welcome-brightgreen.svg)](CONTRIBUTING.md)
[![Sponsor](https://img.shields.io/badge/Sponsor-GitHub-EA4AAA?logo=githubsponsors&logoColor=white)](https://github.com/sponsors/Rahulchaube1)
[![Buy Me A Coffee](https://img.shields.io/badge/Buy_Me_A_Coffee-FFDD00?logo=buy-me-a-coffee&logoColor=black)](https://buymeacoffee.com/rahulchaube)

</div>

---

## ✨ Why This Project Exists

Most RL tutorials treat the environment (`gymnasium.make(...)`) and the agent (`torch.nn` / `stable-baselines3`) as black boxes. **Rocket Lander RL** implements **every single layer from first principles** in clean, readable, well-tested Python + NumPy:

1. **Custom Space & Env Primitives** — `Space`, `Box`, `Discrete`, `Env`, and `SyncVectorEnv` following the standard `reset()` / `step()` 5-tuple protocol.
2. **Custom 2D Rigid-Body Physics Engine** — 4th-order Runge-Kutta (**RK4**) integration with sub-stepping, variable mass & moment of inertia as fuel burns, linear + quadratic aerodynamic drag, stochastic wind gusts, procedural terrain with a flat landing pad, and world-space landing leg / body collision detection.
3. **Custom Pure-NumPy RL Agent** — 2-layer `tanh` `MLPPolicy`, from-scratch `AdamOptimizer`, and **Antithetic Evolution Strategies (OpenAI-ES)** with common random numbers and centered rank fitness shaping.
4. **Proven to Solve the Task** — Trains from scratch on CPU in under 2 minutes and achieves **90.0% soft-landing success on 50 unseen episodes with wind gusts enabled**.

---

## 🎬 Live ASCII Landing Replay (Trained Pure-NumPy Agent)

```text
Start (step=0):   x=-5.68m, y=18.78m, vx=+1.31 m/s, vy=+0.33 m/s, theta=+7.3°, fuel=100.0%
Touchdown (236):  x=-1.72m, y= 1.17m, vx=-0.30 m/s, vy=-0.30 m/s, theta=-3.3°, fuel= 64.2%

+-------------------------------------------------------------+
|                                                             |
|                     A   <-- Spawn (drifting, tilted)        |
|                                                             |
|                             ...                             |
|                                                             |
|             ^^                                              |
|          ^^^##^^^                    ^^^^^^^^^^^^^^         |
|^^^^^ ^^^^########^^^^^^   A        ^^##############^^       |
|#####^##################^^=.=======^##################^^^^^^^|
+-------------------------------------------------------------+
step=236 | x=-1.72m y= 1.17m | vx=-0.30 vy=-0.30 | theta= -3.3deg | fuel= 64.2%
Outcome: landed in 236 steps (fuel=64.2%)
```

---

## 🏗️ Architecture

```mermaid
flowchart LR
    A[MLPPolicy<br/>Pure NumPy 2-layer tanh] -->|"[main_throttle, side_throttle]"| B[RocketLanderEnv<br/>reset / step / render]
    B --> C[RK4 Physics Engine<br/>Variable Mass + Drag + Wind]
    C --> D[Procedural Terrain &<br/>Leg/Body Collision]
    D -->|10-D Obs + Shaped Reward| B
    B -->|Rollout Returns| E[EvolutionStrategiesTrainer<br/>Antithetic ES + Rank Shaping + Adam]
    E -->|Updated Weights| A
```

---

## 🔬 Environment Specification

### Observation Space — `Box(shape=(10,), dtype=float32)`

| Index | Feature | Normalization / Range | Description |
| :---: | :--- | :---: | :--- |
| `0` | `x` | `x / 20.0` | Horizontal offset from landing pad center |
| `1` | `y` | `y / 25.0` | Altitude above landing pad |
| `2` | `vx` | `vx / 15.0` | Horizontal velocity |
| `3` | `vy` | `vy / 15.0` | Vertical velocity |
| `4` | `sin(theta)` | `[-1, 1]` | Sine of rocket tilt angle |
| `5` | `cos(theta)` | `[-1, 1]` | Cosine of rocket tilt angle |
| `6` | `omega` | `omega / 5.0` | Angular velocity |
| `7` | `fuel` | `[0, 1]` | Remaining fuel fraction |
| `8` | `left_leg_contact` | `{0.0, 1.0}` | Left landing leg terrain contact |
| `9` | `right_leg_contact` | `{0.0, 1.0}` | Right landing leg terrain contact |

### Action Space — `Box(low=[0.0, -1.0], high=[1.0, 1.0], dtype=float32)`

| Index | Control | Range | Effect |
| :---: | :--- | :---: | :--- |
| `0` | `main_throttle` | `[0.0, 1.0]` | Main engine thrust along rocket body axis `(-sin θ, cos θ)` |
| `1` | `side_throttle` | `[-1.0, 1.0]` | Attitude RCS torque (+CCW / -CW) and small lateral RCS push |

### Physics & Dynamics (`rocket_rl/physics.py`)

- **Variable Mass & Inertia**: $m(f) = m_{\text{dry}} + f \cdot m_{\text{fuel}}$, $I(f) = 0.45 \cdot m(f)$.
- **Aerodynamic Drag**: $\mathbf{F}_{\text{drag}} = -(c_1 + c_2 \|\mathbf{v}\|)\mathbf{v}$ and $\tau_{\text{drag}} = -c_\omega \omega$.
- **Wind Disturbances**: Stochastic horizontal wind gusts updated each step (can be toggled with `enable_wind=False`).
- **Numerical Integration**: 4th-order Runge-Kutta (**RK4**) with 4 sub-steps per `dt = 0.05s` step (`h = 0.0125s`).
- **Terrain**: Procedural smooth hills with a guaranteed flat landing pad `h(x) = 0` for `|x| <= 3.0m`.

### Reward Shaping & Soft-Landing Criteria

- **Dense Potential-Based Shaping**: $r_{\text{shape}} = \Phi(s') - \Phi(s)$ rewarding lower distance to pad, lower speed, upright posture, and low spin without creating hover-loop exploits.
- **Fuel & Step Cost**: Small penalty (`-0.015 * main - 0.005 * |side| - 0.005`) to encourage crisp, fuel-efficient landings.
- **Soft Touchdown (`+120` + up to `+20` center precision + up to `+25` fuel bonus)**:
  - On landing pad (`|x| <= 3.0m`), no body/nose collision, leg contact, `|theta| <= 0.26 rad` (~15°), `|vx| <= 1.8 m/s`, `|vy| <= 2.6 m/s`, `|omega| <= 1.2 rad/s`.
- **Crash Penalty**: Smooth, uncapped penalty proportional to impact speed, pad miss distance, and tilt angle (`-(30 + 10*speed + 6*pad_miss + 20*|theta|)`).

---

## 📊 Verified Benchmark Results

Evaluated on **50 held-out unseen seeds** (`50000..50049`) with stochastic wind enabled, trained using pure-NumPy Antithetic ES (`population=40`, `iterations=120`, `hidden_dim=24`, `314` parameters):

| Metric | Value |
| :--- | :---: |
| **Soft-Landing Success Rate** | **90.0%** (45 / 50) |
| **Crash Rate** | 10.0% (5 / 50) |
| **Timeout Rate** | 0.0% (0 / 50) |
| **Mean Held-Out Return** | **+191.98** (± 68.36) |
| **Mean Remaining Fuel** | **67.7%** |
| **Mean Episode Length** | 232.7 steps (~11.6s) |
| **Unit Test Suite** | **22 / 22 passing** (0.19s) |

---

## 🚀 Quick Start

### 1. Installation

```bash
git clone https://github.com/Rahulchaube1/rocket-lander-rl.git
cd rocket-lander-rl
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
```

### 2. Run the Environment

```python
from rocket_rl import RocketLanderEnv

env = RocketLanderEnv(enable_wind=True)
obs, info = env.reset(seed=42)

for _ in range(300):
    action = env.action_space.sample()  # [main_throttle, side_throttle]
    obs, reward, terminated, truncated, info = env.step(action)
    if terminated or truncated:
        print(f"Outcome: {info['outcome']} | Fuel left: {info['fuel']*100:.1f}%")
        print(env.render())
        break
```

### 3. Vectorized Rollouts (`SyncVectorEnv`)

```python
import numpy as np
from rocket_rl import RocketLanderEnv, SyncVectorEnv

vec_env = SyncVectorEnv([lambda: RocketLanderEnv() for _ in range(4)])
obs, infos = vec_env.reset(seed=0)
actions = np.tile(np.array([0.45, 0.0], dtype=np.float32), (4, 1))
next_obs, rewards, terminateds, truncateds, infos = vec_env.step(actions)
```

### 4. Train & Evaluate the Pure-NumPy RL Agent

```bash
python train.py --iterations 120 --population 40 --replay
```

CLI options:
- `--iterations` (default `80`): Number of ES generations
- `--population` (default `32`): Even population size for antithetic perturbations
- `--hidden-dim` (default `24`): Hidden units in the 2-layer `tanh` MLP
- `--no-wind`: Disable wind gusts for an easier baseline
- `--save-path`: Output `.npz` path for trained weights
- `--replay`: Print an ASCII start-to-touchdown replay after training

### 5. Run the Test Suite

```bash
pytest -v
```

---

## 📂 Project Structure

```text
rocket-lander-rl/
├── rocket_rl/
│   ├── __init__.py        # Public package exports
│   ├── spaces.py          # From-scratch Space, Box, Discrete
│   ├── env.py             # Base Env ABC & SyncVectorEnv
│   ├── physics.py         # RK4 2D rigid-body physics, terrain & collision
│   ├── rocket_lander.py   # RocketLanderEnv + potential shaping + ASCII renderer
│   └── agent.py           # Pure-NumPy MLPPolicy, AdamOptimizer, Antithetic ES
├── tests/
│   ├── test_spaces.py     # Space bounds, clipping, seeding tests
│   ├── test_physics.py    # Analytical free-fall, thrust, torque, fuel, terrain tests
│   ├── test_env.py        # Reset/step contract, landing, crash, timeout, vector env
│   └── test_agent.py      # Policy round-trip, Adam quadratic test, ES smoke test
├── train.py               # CLI trainer, evaluator & ASCII replay
├── pyproject.toml         # Package metadata & pytest config
├── CONTRIBUTING.md        # Contributor guide & good first issues
├── CODE_OF_CONDUCT.md     # Community guidelines
└── LICENSE                # MIT License
```

---

## 🗺️ Roadmap & Ways to Contribute

Contributions of all sizes are welcome! Check out [CONTRIBUTING.md](CONTRIBUTING.md) to get started. Some exciting ideas:

- [ ] **More Pure-NumPy Algorithms**: Implement PPO, REINFORCE with GAE, or CMA-ES in pure NumPy to benchmark against ES.
- [ ] **Moving Drone Ship Pad**: Optional ocean barge landing pad that sways horizontally.
- [ ] **Visual Renderer / GIF Export**: Optional Matplotlib or Pygame renderer for high-FPS video/GIF exports.
- [ ] **Multi-Env Parallelism**: `AsyncVectorEnv` using `multiprocessing` for faster ES rollouts.
- [ ] **Optional Gymnasium Wrapper**: Thin adapter for plugging `RocketLanderEnv` into Stable-Baselines3 / CleanRL.

---

## 🤝 Contributing

Please read [CONTRIBUTING.md](CONTRIBUTING.md) and [CODE_OF_CONDUCT.md](CODE_OF_CONDUCT.md) before submitting a pull request. If you find this project useful for learning RL from first principles, consider giving it a ⭐!

---

## 👨‍💻 Author, Follow & Support

Built by **Rahul Chaube** (Founder, [EverestQ](https://www.everestqai.com/)). Follow along for more from-scratch AI/ML systems, RL runtimes, and open-source developer tools:

<div align="center">

[![GitHub](https://img.shields.io/badge/GitHub-Rahulchaube1-181717?style=for-the-badge&logo=github&logoColor=white)](https://github.com/Rahulchaube1)
[![X (Twitter)](https://img.shields.io/badge/X-@RahulChaube__-000000?style=for-the-badge&logo=x&logoColor=white)](https://x.com/RahulChaube_)
[![LinkedIn](https://img.shields.io/badge/LinkedIn-Rahul_Chaube-0A66C2?style=for-the-badge&logo=linkedin&logoColor=white)](https://www.linkedin.com/in/rahulchaube1/)
[![Portfolio](https://img.shields.io/badge/Portfolio-rahulchaube1.com-0284c7?style=for-the-badge&logo=safari&logoColor=white)](https://www.rahulchaube1.com/)
[![EverestQ](https://img.shields.io/badge/EverestQ-everestqai.com-6366F1?style=for-the-badge&logo=vercel&logoColor=white)](https://www.everestqai.com/)

</div>

### ☕ Support This Open-Source Work

If this project helped you learn RL from scratch or inspired your own work, you can support future open-source releases:

<div align="center">

[![Buy Me A Coffee](https://img.shields.io/badge/Buy_Me_A_Coffee-FFDD00?style=for-the-badge&logo=buy-me-a-coffee&logoColor=black)](https://buymeacoffee.com/rahulchaube)
[![GitHub Sponsors](https://img.shields.io/badge/Sponsor_on_GitHub-EA4AAA?style=for-the-badge&logo=githubsponsors&logoColor=white)](https://github.com/sponsors/Rahulchaube1)

</div>

---

## 📄 License

This project is licensed under the **MIT License** — see the [LICENSE](LICENSE) file for details.
