"""Controlled PPO comparison with optional potential-based shaping."""
from argparse import ArgumentParser
from collections import defaultdict, deque
import json
from pathlib import Path

import gymnasium as gym
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.monitor import Monitor

from baseline import evaluate
from levels import SPLITS
from mercury import MercuryEnv
from color_subgoal import ColorSubgoal


GAMMA = 0.99
COLORS = MercuryEnv.COLORS
DIRECTIONS = ((0, -1), (0, 1), (-1, 0), (1, 0))


def exit_distances(board, gate_closed):
    """Shortest safe distance to the exit in (tile, color) space."""
    tiles = {
        (x, y): tile
        for y, row in enumerate(board)
        for x, tile in enumerate(row)
        if tile not in (" ", "#", "!") and not (gate_closed and tile == "X")
    }
    predecessors = defaultdict(list)
    exits = []
    for (x, y), tile in tiles.items():
        for color in range(3):
            if tile in COLORS and COLORS[tile] != color:
                continue
            if tile in ("b", "g") and COLORS[tile.upper()] != color:
                continue
            state = (x, y, color)
            if tile == "E":
                exits.append(state)
            for dx, dy in DIRECTIONS:
                nx, ny = x + dx, y + dy
                neighbor = tiles.get((nx, ny))
                if neighbor is None:
                    continue
                if neighbor in ("b", "g") and COLORS[neighbor.upper()] != color:
                    continue
                next_color = COLORS.get(neighbor, color)
                predecessors[nx, ny, next_color].append(state)

    distances = dict.fromkeys(exits, 0)
    queue = deque(exits)
    while queue:
        state = queue.popleft()
        for previous in predecessors[state]:
            if previous not in distances:
                distances[previous] = distances[state] + 1
                queue.append(previous)
    return distances


class ProgressReward(gym.Wrapper):
    """Add gamma * Phi(next_state) - Phi(state) during training."""

    def __init__(self, env, scale):
        super().__init__(env)
        self.scale = scale
        self.cache = {}

    def reset(self, **kwargs):
        observation, info = self.env.reset(**kwargs)
        self.potential = self._potential()
        return observation, info

    def _potential(self):
        key = (self.env.board, self.env.gate_closed)
        if key not in self.cache:
            self.cache[key] = exit_distances(*key)
        distances = self.cache[key]
        x, y = map(int, self.env.position)
        unreachable = max(distances.values(), default=0) + 1
        return -self.scale * distances.get((x, y, self.env.color), unreachable)

    def step(self, action):
        observation, reward, terminated, truncated, info = self.env.step(action)
        # SB3 bootstraps time-limit truncations, so keep the next potential there.
        next_potential = 0.0 if terminated else self._potential()
        shaped = reward + GAMMA * next_potential - self.potential
        self.potential = next_potential
        return observation, shaped, terminated, truncated, info


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--steps", type=int, default=100_000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--progress", type=float, default=0.15)
    parser.add_argument("--output", required=True)
    parser.add_argument(
    "--level",
    choices=SPLITS["train"],
    help="Addestra PPO su una sola mappa di training.",
)
    parser.add_argument(
    "--family",
    choices=("navigation", "color"),
    help="Addestra PPO sulle mappe di training della famiglia scelta.",
)
    parser.add_argument("--subgoal", action="store_true")
    parser.add_argument("--resume", type=str, default=None)
    args = parser.parse_args()
    if args.steps < 1 or args.progress < 0:
        parser.error("Use --steps > 0 and --progress >= 0.")

    torch.set_num_threads(1)

    if args.level and args.family:
        parser.error("Usa un solo filtro tra --level e --family.")

    training_levels = SPLITS["train"]
    if args.level:
        training_levels = (args.level,)
    elif args.family:
        training_levels = tuple(
            level for level in training_levels
            if level.startswith(f"{args.family}_")
        )

    env = MercuryEnv(training_levels)

    if args.progress:
        env = ProgressReward(env, args.progress)

    if args.subgoal:
        env = ColorSubgoal(env)

    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=False)
    monitored = Monitor(env, str(output / "episodes"))
    try:
        if args.resume:
            model = PPO.load(
                args.resume,
                env=monitored,
                device="cpu",
                seed=args.seed,
                verbose=1
            )
        else:
            model = PPO(
                "MlpPolicy", monitored,
                n_steps=1024,
                batch_size=64,
                gamma=GAMMA,
                seed=args.seed,
                device="cpu",
                verbose=1
            )

        model.learn(
            total_timesteps=args.steps,
            reset_num_timesteps=not bool(args.resume)
        )
        model.save(output / "ppo")
    finally:
        monitored.close()

    report = {
        "seed": args.seed,
        "training_steps": model.num_timesteps,
        "progress_scale": args.progress,
        "training_levels": list(training_levels),
        "subgoal": args.subgoal,
        "train": evaluate(model, SPLITS["train"], args.seed, subgoal=args.subgoal),
        "dev": evaluate(model, SPLITS["dev"], args.seed, subgoal=args.subgoal),
    }
    serialized = json.dumps(report, indent=2)
    (output / "dev.json").write_text(serialized + "\n", encoding="utf-8")
    print(serialized)


if __name__ == "__main__":
    main()
