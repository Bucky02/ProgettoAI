import argparse
import json
from time import perf_counter

from stable_baselines3 import PPO

from color_subgoal import ColorSubgoal
from goal_planner import choose_reachable_goal
from levels import LEVELS
from mercury import MercuryEnv
from slm_planner import SLMPlanner


class MeasuredSLMPlanner(SLMPlanner):
    def reset(self):
        super().reset()
        self.requests = []

    def _request_plan(self, state):
        started = perf_counter()
        plan = super()._request_plan(state)
        self.requests.append({
            "seconds": round(perf_counter() - started, 3),
            "plan": list(plan),
            "accepted_by_parser": bool(plan),
        })
        return plan


def run_episode(level, mode, model, seed):
    simulation = MercuryEnv([level])
    planner = None

    if mode == "heuristic":
        env = ColorSubgoal(simulation, planner=choose_reachable_goal)
    elif mode in ("slm", "slm_replan"):
        planner = MeasuredSLMPlanner(replan=(mode == "slm_replan"))
        env = ColorSubgoal(simulation, planner=planner)
    else:
        env = simulation

    try:
        if model.observation_space.shape != env.observation_space.shape:
            raise ValueError(f"{mode}: checkpoint incompatibile con l'osservazione")

        started = perf_counter()
        obs, _ = env.reset(seed=seed)
        total_reward = 0.0

        while True:
            action, _ = model.predict(obs, deterministic=True)
            obs, reward, terminated, truncated, info = env.step(int(action))
            total_reward += reward
            if terminated or truncated:
                break

        requests = planner.requests if planner is not None else []
        return {
            "level": level,
            "mode": mode,
            "seed": seed,
            "success": bool(info["is_success"]),
            "steps": simulation.elapsed,
            "mass": float(simulation.mass),
            "game_return": round(total_reward, 4),
            "wall_seconds": round(perf_counter() - started, 3),
            "slm_calls": len(requests),
            "slm_wait_seconds": round(sum(item["seconds"] for item in requests), 3),
            "slm_requests": requests,
        }
    finally:
        env.close()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--level", required=True, choices=LEVELS)
    parser.add_argument("--baseline", required=True)
    parser.add_argument("--controller", required=True)
    parser.add_argument("--seed", type=int, default=43)
    args = parser.parse_args()

    baseline = PPO.load(args.baseline, device="cpu")
    controller = PPO.load(args.controller, device="cpu")

    for mode, model in (
        ("ppo", baseline),
        ("heuristic", controller),
        ("slm", controller),
        ("slm_replan", controller),
    ):
        result = run_episode(args.level, mode, model, args.seed)
        print("RISULTATO | " + json.dumps(result, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()