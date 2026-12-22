from collections import deque
import gymnasium as gym
import numpy as np
from goal_planner import choose_goal, valid_goal

class ColorSubgoal(gym.Wrapper):
    """Aggiunge all'osservazione lo spostamento verso il subgoal attivo."""

    def __init__(self, env, planner=choose_goal):
        super().__init__(env)
        self.planner = planner
                # Velocità (2), posizione entro la cella (2), offset (2), vicini (4).
        self.observation_space = gym.spaces.Box(
            low=np.array([-1, -1, -1, -1, -1, -1, 0, 0, 0, 0], dtype=np.float32),
            high=np.ones(10, dtype=np.float32),
            dtype=np.float32,
        )

    def reset(self, **kwargs):
        observation, info = self.env.reset(**kwargs)
        reset_planner = getattr(self.planner, "reset", None)
        if reset_planner is not None:
            reset_planner()
        targets = {
            tile: np.array([x + 0.5, y + 0.5])
            for y, row in enumerate(self.env.board)
            for x, tile in enumerate(row)
            if tile in ("B", "G", "b", "g", "E")
        }
        self.exit_target = targets["E"]
        self.gate = next((tile for tile in ("b", "g") if tile in targets), None)
        self.gate_reached = False
        self.required_color = None
        if self.gate is not None:
            self.gate_target = targets[self.gate]
            station_tile = self.gate.upper()
            stations = [
                np.array([x + 0.5, y + 0.5])
                for y, row in enumerate(self.env.unwrapped.board)
                for x, tile in enumerate(row)
                if tile == station_tile
            ]
            self.station_target = stations[0]
            self.alt_station_target = stations[1] if len(stations) > 1 else None            
            self.required_color = self.env.COLORS[self.gate.upper()]
        return self._with_goal(observation), info

    def step(self, action):
        observation, reward, terminated, truncated, info = self.env.step(action)
        x, y = map(int, self.env.position)
        if self.gate is not None and self.env.board[y][x] == self.gate:
            self.gate_reached = True
        return self._with_goal(observation), reward, terminated, truncated, info

    def _with_goal(self, observation):
        env = self.env.unwrapped

        targets = {"exit": self.exit_target.tolist()}
        if self.gate is not None:
            targets["station"] = self.station_target.tolist()
            targets["gate"] = self.gate_target.tolist()

            if self.alt_station_target is not None:
                targets["station_alt"] = self.alt_station_target.tolist()

        state = {
            "position": env.position.tolist(),
            "velocity": env.velocity.tolist(),
            "mass": float(env.mass),
            "step": env.elapsed,
            "episode_done": env.done,        
            "color": int(env.color),
            "required_color": self.required_color,
            "gate_reached": self.gate_reached,
            "barrier_closed": env.gate_closed,
            "board": list(env.board),
            "targets": targets,
        }

        if getattr(self.planner, "uses_reachability", False):            
            state["reachable_targets"] = [
                goal
                for goal, target in targets.items()
                if valid_goal(goal, state)
                and self._next_waypoint(np.asarray(target, dtype=float)) is not None
            ]

        proposed_goal = self.planner(state)
        fallback_goal = choose_goal(state)

        self.current_goal = None

        # In assenza di un percorso valido, indica il centro della cella corrente.
        self.current_target = np.floor(env.position) + 0.5
        self.current_waypoint = self.current_target

        for goal in (proposed_goal, fallback_goal):
            if not valid_goal(goal, state):
                continue

            target = np.asarray(targets[goal], dtype=float)
            waypoint = self._next_waypoint(target)
            if waypoint is not None:
                self.current_goal = goal
                self.current_target = target
                self.current_waypoint = waypoint
                break

            if goal == fallback_goal:
                break

        offset = (self.current_waypoint - env.position) / env.MAP_SHAPE[::-1]
        x, y = map(int, env.position)
        position_in_cell = 2.0 * (env.position - np.array([x, y]) - 0.5)
        velocity = env.velocity / env.MAX_SPEED
        rows, columns = env.MAP_SHAPE
        passable = []

        for dx, dy in ((0, -1), (0, 1), (-1, 0), (1, 0)):
            nx, ny = x + dx, y + dy
            if not (0 <= nx < columns and 0 <= ny < rows):
                passable.append(0.0)
                continue

            tile = env.board[ny][nx]
            passable.append(float(tile not in (" ", "!") and not env._blocked(tile)))

        return np.concatenate(
            (velocity, position_in_cell, offset, passable)
        ).astype(np.float32)

    def _next_waypoint(self, target):
        env = self.env.unwrapped
        start = tuple(map(int, env.position))
        goal = tuple(map(int, target))

        if start == goal:
            return target

        queue = deque([start])
        visited = {start}
        first_step = {}
        rows, columns = env.MAP_SHAPE

        while queue:
            x, y = queue.popleft()
            for dx, dy in ((0, -1), (0, 1), (-1, 0), (1, 0)):
                nx, ny = x + dx, y + dy
                cell = (nx, ny)
                if cell in visited or not (0 <= nx < columns and 0 <= ny < rows):
                    continue

                tile = env.board[ny][nx]
                if tile in (" ", "!") or env._blocked(tile):
                    continue

                first_step[cell] = first_step.get((x, y), cell)
                if cell == goal:
                    return np.array(first_step[cell], dtype=float) + 0.5

                visited.add(cell)
                queue.append(cell)

        # Se al momento non esiste un percorso, proponi la cella corrente.
        return None