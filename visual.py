import argparse
import pygame
from levels import LEVELS
from mercury import MercuryEnv
from color_subgoal import ColorSubgoal
from concurrent.futures import ThreadPoolExecutor
from time import perf_counter

CELL = 90
MARGIN = 16
HUD = 148
FPS = 60

TILES = {
    " ": (17, 23, 31),
    ".": (62, 75, 91),
    "S": (62, 75, 91),
    "#": (36, 44, 56),
    "!": (157, 62, 65),
    "E": (150, 113, 43),
    "B": (51, 112, 199),
    "b": (51, 112, 199),
    "G": (43, 132, 89),
    "g": (43, 132, 89),
    "X": (113, 79, 156),
}
LABELS = {
    "S": "START",
    "!": "TRAPPOLA",
    "E": "USCITA",
    "B": "COLORE",
    "G": "COLORE",
}
MASS_COLORS = ((213, 226, 239), (93, 175, 255), (88, 224, 149))
ARROWS = (
    (pygame.K_UP, 1),
    (pygame.K_DOWN, 2),
    (pygame.K_LEFT, 3),
    (pygame.K_RIGHT, 4),
)


def draw(screen, env, font, small_font, status, replay, subgoal=None, tilt=0):
    screen.fill((12, 17, 24))

    for y, row in enumerate(env.board):
        for x, tile in enumerate(row):
            rect = pygame.Rect(
                MARGIN + x * CELL, MARGIN + y * CELL, CELL - 2, CELL - 2
            )
            pygame.draw.rect(screen, TILES[tile], rect, border_radius=6)
            label = LABELS.get(tile)
            if tile == "X":
                label = "BLOCCO" if env._blocked(tile) else "VARCO"
            elif tile in ("b", "g"):
                label = "PORTA CHIUSA" if env._blocked(tile) else "PORTA APERTA"
                label = "CHIUSA" if env._blocked(tile) else "APERTA"

            if label:
                text = small_font.render(label, True, (255, 255, 255))
                screen.blit(text, text.get_rect(center=(rect.centerx, rect.top + 15)))

    if subgoal is not None:
        target = tuple(round(MARGIN + value * CELL) for value in subgoal.current_target)
        waypoint = tuple(round(MARGIN + value * CELL) for value in subgoal.current_waypoint)

        pygame.draw.circle(screen, (255, 208, 91), target, 33, width=3)
        pygame.draw.circle(screen, (103, 233, 248), waypoint, 27, width=3)


    center = tuple(round(MARGIN + coordinate * CELL) for coordinate in env.position)
    radius = round(10 + 14 * env.mass)
    pygame.draw.circle(screen, (21, 29, 40), center, radius + 3)
    pygame.draw.circle(screen, MASS_COLORS[env.color], center, radius)
    pygame.draw.circle(screen, (246, 250, 255), center, radius, width=2)

    top = MARGIN + len(env.board) * CELL + 12
    light = (235, 241, 249)
    muted = (181, 195, 214)
    amber = (255, 208, 91)
    cyan = (103, 233, 248)

    stats = f"Massa {env.mass:.0%}  |  Passi {env.elapsed}  |  {status}"
    screen.blit(font.render(stats, True, light), (MARGIN, top))

    tilt_name = ("neutro", "su", "giu", "sinistra", "destra")[tilt]
    tilt_label = small_font.render(f"Inclinazione: {tilt_name}", True, light)
    screen.blit(tilt_label, (MARGIN + 34, top + 27))

    origin = pygame.Vector2(MARGIN + 13, top + 34)
    if tilt:
        direction = pygame.Vector2(((0, 0), (0, -1), (0, 1), (-1, 0), (1, 0))[tilt])
        tip = origin + direction * 10
        tail = origin - direction * 8
        side = pygame.Vector2(-direction.y, direction.x) * 5
        base = tip - direction * 7
        pygame.draw.line(screen, light, tail, base, 3)
        pygame.draw.polygon(screen, light, [tip, base + side, base - side])
    else:
        pygame.draw.circle(screen, muted, origin, 5, width=2)

    if subgoal is not None:
        goal_names = {
            "station": "Stazione principale",
            "station_alt": "Stazione alternativa",
            "gate": "Porta colorata",
            "exit": "Uscita",
        }
        goal = goal_names.get(subgoal.current_goal, "Nessun bersaglio raggiungibile")
        goal_label = small_font.render(f"Bersaglio: {goal}", True, amber)
        screen.blit(goal_label, (MARGIN, top + 51))

        legend = small_font.render("Cerchio azzurro: prossimo waypoint", True, cyan)
        screen.blit(legend, (MARGIN, top + 72))

        reason = getattr(subgoal.planner, "last_replan_reason", None)
        if reason:
            reason_text = reason.replace(
                "bersaglio station irraggiungibile",
                "stazione principale irraggiungibile",
            )
            event = small_font.render(f"Ultimo cambio di piano: {reason_text}", True, amber)
            screen.blit(event, (MARGIN, top + 93))

    controls = "Spazio avvia / pausa" if replay else "Frecce per inclinare"
    controls += "  |  R ricomincia  |  Esc esci"
    screen.blit(small_font.render(controls, True, muted), (MARGIN, top + 114))
    pygame.display.flip()

def wait_for_simulation(
    future, screen, font, clock, message="Pianificazione iniziale SLM..."
):
    started = perf_counter()
    message_shown = False

    while not future.done():
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                return None
            if event.type == pygame.KEYDOWN and event.key == pygame.K_ESCAPE:
                return None

        if not message_shown and perf_counter() - started >= 0.15:
            text = font.render(message, True, (255, 208, 91))
            hud_top = screen.get_height() - HUD
            pygame.draw.rect(
                screen,
                (12, 17, 24),
                (0, hud_top, screen.get_width(), HUD),
            )
            screen.blit(text, (MARGIN, hud_top + 12))
            pygame.display.flip()
            message_shown = True

        clock.tick(FPS)

    # Scarta il tempo trascorso in attesa della risposta.
    clock.tick()
    return future.result()

def main():
    parser = argparse.ArgumentParser(description="Gioca o guarda un checkpoint PPO.")
    parser.add_argument("level", nargs="?", choices=LEVELS)
    parser.add_argument("--checkpoint", help="Percorso del checkpoint PPO.")
    parser.add_argument("--hz", type=float, default=10, help="Passi del simulatore al secondo.")
    parser.add_argument("--subgoal", action="store_true")
    parser.add_argument("--slm", action="store_true")
    parser.add_argument("--replan", action="store_true")
    parser.add_argument("--resume", type=str, default=None)
    args = parser.parse_args()
    if args.slm and not args.subgoal:
        parser.error("--slm richiede --subgoal.")
    if args.replan and not args.slm:
        parser.error("--replan richiede --slm.")
    if not 1 <= args.hz <= FPS:
        parser.error("--hz deve essere compreso tra 1 e 60.")

    level = args.level or ("color_dev" if args.checkpoint else "color_train_a")
    simulation = MercuryEnv([level])
    if args.slm:
        from slm_planner import SLMPlanner

        env = ColorSubgoal(simulation, planner=SLMPlanner(replan=args.replan))
    elif args.subgoal:
        from goal_planner import choose_reachable_goal

        env = ColorSubgoal(simulation, planner=choose_reachable_goal)
    else:
        env = simulation

    model = None
    if args.checkpoint:
        from stable_baselines3 import PPO

        model = PPO.load(args.checkpoint, device="cpu")

    pygame.init()
    worker = ThreadPoolExecutor(max_workers=1) if args.slm else None
    try:
        rows, columns = simulation.MAP_SHAPE
        screen = pygame.display.set_mode(
            (columns * CELL + 2 * MARGIN, rows * CELL + MARGIN + HUD)
        )
        pygame.display.set_caption(f"Mercury 2D | {level}")
        font = pygame.font.Font(None, 24)
        small_font = pygame.font.Font(None, 19)
        clock = pygame.time.Clock()

        def reset_episode():
            if worker is None:
                return env.reset()
            return wait_for_simulation(worker.submit(env.reset), screen, font, clock)

        reset_result = reset_episode()
        if reset_result is None:
            return
        observation, _ = reset_result
        last_action = 0
        paused = model is not None
        finished = False
        result = ""
        elapsed = 0.0
        step_period = 1 / args.hz

        while True:
            frame_time = clock.tick(FPS) / 1000
            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    return
                if event.type != pygame.KEYDOWN:
                    continue
                if event.key == pygame.K_ESCAPE:
                    return
                if event.key == pygame.K_r:
                    reset_result = reset_episode()
                    if reset_result is None:
                        return
                    observation, _ = reset_result
                    last_action = 0
                    paused = model is not None
                    finished = False
                    elapsed = 0.0
                if event.key == pygame.K_SPACE and model is not None and not finished:
                    paused = not paused
                    elapsed = 0.0

            if not paused and not finished:
                keys = pygame.key.get_pressed()
                if model is None:
                    action = next((value for key, value in ARROWS if keys[key]), 0)

                # Prima della prima inclinazione, il timer resta fermo.
                if model is not None or simulation.elapsed > 0 or action != 0:
                    elapsed += frame_time
                    if elapsed >= step_period and not finished:
                        elapsed %= step_period
                        if model is not None:
                            prediction, _ = model.predict(observation, deterministic=True)
                            action = int(prediction)

                        if model is not None and args.subgoal and simulation.elapsed < 100:
                            x, y = simulation.position
                            vx, vy = simulation.velocity
                            wx, wy = env.current_waypoint
                            action_name = ("neutro", "su", "giu", "sinistra", "destra")[action]
                            print(
                                f"Passo {simulation.elapsed + 1:02d} | "
                                f"pos=({x:.2f}, {y:.2f}) | vel=({vx:.2f}, {vy:.2f}) | "
                                f"waypoint=({wx:.1f}, {wy:.1f}) | azione={action_name}"
                            )

                        if worker is None:
                            step_result = env.step(action)
                        else:
                            pending_step = simulation.elapsed + 1
                            future = worker.submit(env.step, action)
                            step_result = wait_for_simulation(
                                future,
                                screen,
                                font,
                                clock,
                                message=f"Passo {pending_step} in corso | Ripianificazione SLM...",
                            )
                            
                        if step_result is None:
                            return

                        observation, _, terminated, truncated, info = step_result
                        last_action = action
                        finished = terminated or truncated
                        if finished:
                            if info["is_success"]:
                                result = "Livello completato"
                            elif truncated:
                                result = "Tempo scaduto"
                            else:
                                result = "Massa insufficiente"
                            print(f"ESITO | {result} | passi={simulation.elapsed} | massa={simulation.mass:.0%}")

            status = result if finished else "Pausa" if paused else "In corso"
            draw(
                screen,
                simulation,
                font,
                small_font,
                status,
                replay=model is not None,
                subgoal=env if args.subgoal else None,
                tilt=last_action,
            )
    finally:
        pygame.quit()
        if worker is not None:
            worker.shutdown(wait=True)
        env.close()


if __name__ == "__main__":
    main()