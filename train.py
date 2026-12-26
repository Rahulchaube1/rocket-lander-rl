"""Train and evaluate the from-scratch NumPy RL agent on RocketLanderEnv."""

from __future__ import annotations

import argparse
from pathlib import Path
import time

from rocket_rl import (
    EvolutionStrategiesTrainer,
    MLPPolicy,
    RocketLanderEnv,
    evaluate_policy,
)


def main() -> None:
    parser = argparse.ArgumentParser(description="Train a pure-NumPy RL agent on RocketLanderEnv")
    parser.add_argument("--iterations", type=int, default=80, help="ES training iterations")
    parser.add_argument("--population", type=int, default=32, help="ES population size (even)")
    parser.add_argument("--hidden-dim", type=int, default=24, help="Policy MLP hidden units")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument("--save-path", type=str, default="trained_policy.npz", help="Output policy file")
    parser.add_argument("--no-wind", action="store_true", help="Disable wind disturbances")
    parser.add_argument("--replay", action="store_true", help="Print an ASCII replay after training")
    args = parser.parse_args()

    env_fn = lambda: RocketLanderEnv(enable_wind=not args.no_wind)
    env = env_fn()

    policy = MLPPolicy(
        obs_dim=env.observation_space.shape[0],
        act_dim=env.action_space.shape[0],
        hidden_dim=args.hidden_dim,
        action_low=env.action_space.low,
        action_high=env.action_space.high,
        seed=args.seed,
    )

    print(f"RocketLanderEnv | obs_dim={policy.obs_dim}, act_dim={policy.act_dim}, params={policy.num_params}")
    t0 = time.perf_counter()

    trainer = EvolutionStrategiesTrainer(
        env_fn=env_fn,
        policy=policy,
        population_size=args.population,
        sigma=0.14,
        lr=0.05,
        weight_decay=0.002,
        episodes_per_eval=3,
        seed=args.seed,
    )
    trainer.train(iterations=args.iterations, eval_every=10, eval_episodes=20, verbose=True)

    elapsed = time.perf_counter() - t0
    save_path = Path(args.save_path)
    policy.save(save_path)

    # Final held-out evaluation on 50 unseen seeds
    test_seeds = [50_000 + i for i in range(50)]
    metrics = evaluate_policy(env, policy, test_seeds)
    print("\n=== Final Held-Out Evaluation (50 unseen episodes) ===")
    print(f"Training time  : {elapsed:.2f}s")
    print(f"Mean return    : {metrics['mean_return']:+.2f} (+/- {metrics['std_return']:.2f})")
    print(f"Landing rate   : {metrics['landing_rate'] * 100:.1f}%")
    print(f"Crash rate     : {metrics['crash_rate'] * 100:.1f}%")
    print(f"Timeout rate   : {metrics['timeout_rate'] * 100:.1f}%")
    print(f"Mean fuel left : {metrics['mean_fuel'] * 100:.1f}%")
    print(f"Mean ep steps  : {metrics['mean_steps']:.1f}")
    print(f"Saved policy   : {save_path.resolve()}")

    if args.replay:
        print("\n=== Sample Episode Replay (seed=50000) ===")
        obs, _ = env.reset(seed=50_000)
        frames = [env.render()]
        while True:
            action = policy.act(obs)
            obs, _, terminated, truncated, info = env.step(action)
            if info["step"] % 20 == 0 or terminated or truncated:
                frames.append(env.render())
            if terminated or truncated:
                print(f"Outcome: {info['outcome']} in {info['step']} steps (fuel={info['fuel']*100:.1f}%)")
                break
        print(frames[0])
        print("...")
        print(frames[-1])


if __name__ == "__main__":
    main()
