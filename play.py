"""Play a level in the terminal, one tilt per turn."""
import argparse

from levels import LEVELS
from mercury import MercuryEnv


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("level", nargs="?", choices=LEVELS, default="navigation_train_a")
    args = parser.parse_args()
    env = MercuryEnv([args.level], render_mode="ansi")
    env.reset()
    actions = {"": 0, "w": 1, "s": 2, "a": 3, "d": 4}
    print("w/a/s/d + Invio per inclinare, solo Invio per neutro, q per uscire.")
    while not env.done:
        print(env.render())
        print(f"Massa {env.mass:.0%} | Colore {('neutro', 'blu', 'verde')[env.color]} "
              f"| Passi {env.elapsed} | Barriera {'chiusa' if env.gate_closed else 'aperta'}")
        try:
            key = input("> ").strip().lower()
        except (EOFError, KeyboardInterrupt):
            break
        if key == "q":
            break
        if key in actions:
            _, _, _, _, info = env.step(actions[key])
    if env.done:
        print("Livello completato." if info["is_success"] else "Livello fallito.")
    env.close()


if __name__ == "__main__":
    main()
