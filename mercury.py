import gymnasium as gym
from gymnasium import spaces
import numpy as np

from levels import LEVELS


class MercuryEnv(gym.Env):
    """Continuous 2D motion on an original tile map."""

    metadata = {"render_modes": ["ansi"]}

    ACTIONS = np.array([(0, 0), (0, -1), (0, 1), (-1, 0), (1, 0)])
    COLORS = {"B": 1, "G": 2}
    TILES = " .#!SEBGbgX"
    MAP_SHAPE = (4, 6)
    MAX_SPEED = 0.24

    def __init__(self, level_names, max_steps=300, closure_step=12, render_mode=None):
        self.level_names = tuple(level_names)
        if not self.level_names or any(name not in LEVELS for name in self.level_names):
            raise ValueError("Select at least one known level.")
        self.max_steps = max_steps
        self.closure_step = closure_step
        self.render_mode = render_mode
        self.action_space = spaces.Discrete(len(self.ACTIONS))
        # Position, velocity, mass, one-hot color, elapsed time, gate flag, map.
        size = 10 + np.prod(self.MAP_SHAPE) * len(self.TILES)
        self.observation_space = spaces.Box(-1, 1, shape=(int(size),), dtype=np.float32)

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        options = options or {}
        self.level = options.get("level")
        if self.level is None:
            self.level = str(self.np_random.choice(self.level_names))
        if self.level not in self.level_names:
            raise ValueError("The requested level is outside this environment's split.")
        height, width = self.MAP_SHAPE
        rows = LEVELS[self.level]
        self.board = tuple(row.ljust(width) for row in rows) + (" " * width,) * (height - len(rows))
        indices = [[self.TILES.index(tile) for tile in row] for row in self.board]
        self.map_features = np.eye(len(self.TILES), dtype=np.float32)[indices].ravel()
        start_y, start_x = next((y, row.index("S")) for y, row in enumerate(self.board) if "S" in row)
        self.position = np.array([start_x + 0.5, start_y + 0.5])
        self.velocity = np.zeros(2)
        self.safe_position = self.position.copy()
        self.mass = 1.0
        self.color = 0
        self.elapsed = 0
        self.gate_closed = False
        self.has_timed_gate = any("X" in row for row in self.board)
        self.done = False
        return self._observation(), self._info()

    def _tile(self, position):
        x, y = np.floor(position).astype(int)
        height, width = self.MAP_SHAPE
        if 0 <= x < width and 0 <= y < height:
            return self.board[y][x]
        return " "

    def _blocked(self, tile):
        required_color = self.COLORS.get(tile.upper()) if tile.islower() else None
        return (
            tile == "#"
            or (tile == "X" and self.gate_closed)
            or (required_color is not None and self.color != required_color)
        )

    def step(self, action):
        if self.done:
            raise RuntimeError("Reset the environment before starting another episode.")
        if not self.action_space.contains(action):
            raise ValueError(f"Invalid action: {action}")
        self.elapsed += 1
        # An occupied timed gate stays open until the agent has left its tile.
        if self.has_timed_gate and self.closure_step is not None and self.elapsed >= self.closure_step:
            self.gate_closed = self._tile(self.position) != "X"
        self.velocity = np.clip(0.82 * self.velocity + 0.075 * self.ACTIONS[action],
                                -self.MAX_SPEED, self.MAX_SPEED)
        reward = -0.01
        for axis in range(2):
            candidate = self.position.copy()
            candidate[axis] += self.velocity[axis]
            if self._blocked(self._tile(candidate)):
                self.velocity[axis] = 0
            else:
                self.position = candidate
        tile = self._tile(self.position)
        if tile in (" ", "!"):
            self.mass = max(0.0, self.mass - 0.25)
            self.position = self.safe_position.copy()
            self.velocity.fill(0)
            reward -= 0.5
        elif tile in (".", "S", "B", "G"):
            self.safe_position = self.position.copy()
        if tile in self.COLORS:
            self.color = self.COLORS[tile]
        success = tile == "E" and self.mass >= 0.25
        terminated = success or self.mass < 0.25
        truncated = self.elapsed >= self.max_steps and not terminated
        if success:
            reward += 2.0 + self.mass
        elif terminated or truncated:
            reward -= 1.0
        self.done = terminated or truncated
        return self._observation(), reward, terminated, truncated, self._info(success)

    def _observation(self):
        color = np.eye(3, dtype=np.float32)[self.color]
        state = np.concatenate((
            self.position / self.MAP_SHAPE[::-1],
            self.velocity / self.MAX_SPEED,
            [self.mass], color,
            [self.elapsed / self.max_steps, float(self.gate_closed)],
            self.map_features,
        ))
        return state.astype(np.float32)

    def _info(self, success=False):
        return {"level": self.level, "is_success": success, "mass": self.mass,
                "steps": self.elapsed, "gate_closed": self.gate_closed}

    def render(self):
        rows = [list(row) for row in self.board]
        x, y = np.floor(self.position).astype(int)
        rows[y][x] = "@"
        return "\n".join("".join(row) for row in rows)
