"""Deterministic checks for movement and level mechanics."""
import numpy as np
from gymnasium.utils.env_checker import check_env

from mercury import MercuryEnv


def move_to(env, x, y):
    target = np.array([x + 0.5, y + 0.5])
    start_mass = env.mass
    for _ in range(35):
        delta = target - env.position
        if np.max(np.abs(delta)) < 0.13 and np.max(np.abs(env.velocity)) < 0.055:
            return
        correction = delta - 3.8 * env.velocity
        axis = int(np.argmax(np.abs(correction)))
        action = 0
        if abs(correction[axis]) > 0.12:
            action = (4 if correction[0] > 0 else 3) if axis == 0 else (2 if correction[1] > 0 else 1)
        _, _, terminated, truncated, info = env.step(action)
        assert env.mass == start_mass
        if terminated or truncated:
            assert info["is_success"]
            return
    raise AssertionError(f"Could not reach waypoint {(x, y)} on {env.level}")


def main():
    env = MercuryEnv(["navigation_train_a"], max_steps=150)
    check_env(env, skip_render_check=True)
    env.reset(seed=42)
    for point in [(3, 0), (3, 2), (4, 2)]:
        move_to(env, *point)
    assert env.done and env.mass == 1.0

    env.reset(seed=42)
    for _ in range(4):
        env.step(3)
    assert env.mass == 0.75

    timeout = MercuryEnv(["navigation_train_a"], max_steps=1)
    timeout.reset()
    _, _, terminated, truncated, _ = timeout.step(0)
    assert truncated and not terminated

    color = MercuryEnv(["color_train_a"])
    color.reset()
    move_to(color, 2, 1)
    for _ in range(12):
        color.step(4)
    assert color.color == 0 and color.position[0] < 3
    move_to(color, 2, 1)
    for point in [(2, 0), (2, 1), (3, 1), (4, 1)]:
        move_to(color, *point)
    assert color.color == 1 and color.done and color.mass == 1.0

    timed = MercuryEnv(["color_train_b"], closure_step=2)
    timed.reset()
    timed.step(0)
    assert not timed.gate_closed
    timed.step(0)
    assert timed.gate_closed
    for point in [(1, 0), (1, 2), (3, 2), (4, 2), (5, 2)]:
        move_to(timed, *point)
    assert timed.done and timed.color == 2 and timed.mass == 1.0
    other_routes = {
        "navigation_train_b": [(1, 0), (1, 1), (3, 1), (3, 3)],
        "navigation_dev": [(2, 2), (2, 0), (4, 0)],
        "navigation_test": [(1, 0), (1, 1), (2, 1), (2, 3), (4, 3)],
        "color_dev": [(1, 1), (1, 0), (3, 0), (3, 1), (4, 1)],
        "color_test": [(1, 1), (1, 0), (4, 0), (4, 1), (5, 1)],
    }
    for level, route in other_routes.items():
        env = MercuryEnv([level])
        env.reset(seed=42)
        for point in route:
            move_to(env, *point)
        assert env.done and env.mass == 1.0

    print("OK: tutte le otto mappe percorribili, API Gymnasium, arrivo, caduta, timeout, porta a colore e chiusura temporizzata")


if __name__ == "__main__":
    main()
