# Contributing to Rocket Lander RL

Thank you for your interest in contributing to **Rocket Lander RL**! Every contribution — bug fixes, new pure-NumPy RL algorithms, physics improvements, tests, or documentation — is welcome.

## Guiding Principle

This repository is built **100% from scratch** with **Python + NumPy only** for the core environment and agents. Please keep core modules (`rocket_rl/`) free of heavy external dependencies (`gymnasium`, `box2d`, `torch`, `tensorflow`). Optional integrations (e.g., Matplotlib rendering or Gymnasium adapters) should be isolated behind optional extras.

## Development Setup

```bash
git clone https://github.com/Rahulchaube1/rocket-lander-rl.git
cd rocket-lander-rl
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
pytest -v
```

## Making Changes

1. Fork the repository and create a feature branch:
   ```bash
   git checkout -b feat/my-feature
   ```
2. Keep code clean, typed (Python 3.10+ type hints), and well-documented.
3. Add or update unit tests in `tests/` covering your changes.
4. Ensure the full test suite passes:
   ```bash
   pytest -v
   ```
5. If you modified physics, rewards, or training logic, verify convergence with:
   ```bash
   python train.py --iterations 120 --population 40 --replay
   ```
6. Open a Pull Request using the PR template and describe what you changed and how you tested it.

## Good First Issues

- Add a pure-NumPy **REINFORCE with baseline** or **CMA-ES** trainer in `rocket_rl/`
- Add an optional **moving ocean drone-ship** landing pad mode
- Add a **multi-process `AsyncVectorEnv`** for faster rollouts
- Add an optional **SVG / GIF trajectory exporter**
- Expand physics unit tests (e.g., conservation of angular momentum with zero drag)
