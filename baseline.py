import argparse
import json
from pathlib import Path

import torch
from stable_baselines3 import PPO
from stable_baselines3.common.env_checker import check_env
from stable_baselines3.common.monitor import Monitor

from levels import SPLITS
from mercury import MercuryEnv
from color_subgoal import ColorSubgoal

def evaluate(model, levels, seed, subgoal=False):
    reports = []
    for level in levels:
        env = MercuryEnv([level])
        if subgoal:
            env = ColorSubgoal(env)
        obs, info = env.reset(seed=seed)
        total = 0.0
        while True:
            action, _ = model.predict(obs, deterministic=True)
            obs, reward, terminated, truncated, info = env.step(int(action))
            total += reward
            if terminated or truncated:
                reports.append({**info, "return": total})
                break
        env.close()
    return reports


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--steps", type=int, default=100_000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", default="runs/baseline_seed42")
    parser.add_argument("--evaluate", choices=("dev", "test"), default="dev")
    parser.add_argument("--checkpoint", help="Evaluate an existing PPO checkpoint.")
    args = parser.parse_args()
    torch.set_num_threads(1)

    if args.checkpoint:
        model = PPO.load(args.checkpoint, device="cpu")
    else:
        if args.evaluate == "test":
            parser.error("Use a frozen --checkpoint for the final test.")
        env = MercuryEnv(SPLITS["train"])
        check_env(env)
        output = Path(args.output)
        output.mkdir(parents=True, exist_ok=False)
        monitored = Monitor(env, str(output / "episodes"))
        model = PPO("MlpPolicy", monitored, n_steps=1024, batch_size=64,
                    seed=args.seed, device="cpu", verbose=1)
        model.learn(total_timesteps=args.steps)
        model.save(output / "ppo")
        monitored.close()
    print(json.dumps(evaluate(model, SPLITS[args.evaluate], args.seed), indent=2))


if __name__ == "__main__":
    main()
