import json
from time import perf_counter
from urllib.error import URLError
from urllib.request import Request, urlopen


class SLMPlanner:
    uses_reachability = True
    def __init__(self, model="qwen2.5:1.5b", replan=False):
        self.model = model
        self.replan = replan
        self.reset()

    def reset(self):
        self.plan = None
        self.previous_barrier_closed = None
        self.active_goal = None
        self.goal_started_at = 0
        self.mass_at_last_plan = None
        self.replan_count = 0
        self.last_replan_reason = None

    def __call__(self, state):
        if state["episode_done"]:
            return None

        step = state["step"]
        mass = state["mass"]
        barrier_closed = state["barrier_closed"]
        barrier_changed = (
            self.previous_barrier_closed is not None
            and barrier_closed != self.previous_barrier_closed
        )
        self.previous_barrier_closed = barrier_closed

        if self.plan is None:
            print("SLM | richiesta piano iniziale")
            self.plan = self._request_plan(state)
            self.mass_at_last_plan = mass

        goal = self._active_goal(state)

        if goal != self.active_goal:
            self.active_goal = goal
            self.goal_started_at = step

        if self.replan and goal is not None and self.replan_count < 3:
            reason = None
            if barrier_changed and goal not in state["reachable_targets"]:
                reason = f"bersaglio {goal} irraggiungibile"
            elif self.mass_at_last_plan - mass >= 0.50:
                reason = "perso almeno il 50% della massa iniziale"
            elif step - self.goal_started_at >= 40:
                reason = f"subgoal {goal} non raggiunto in 40 passi"

            if reason is not None:
                self.last_replan_reason = reason
                print(f"SLM | ripianificazione: {reason}")
                self.plan = self._request_plan(state)
                self.replan_count += 1
                self.mass_at_last_plan = mass
                self.active_goal = self._active_goal(state)
                self.goal_started_at = step

        return self.active_goal

    def _active_goal(self, state):
        while self.plan and self._reached(self.plan[0], state):
            self.plan.pop(0)
        return self.plan[0] if self.plan else None

    @staticmethod
    def _reached(goal, state):
        if goal in ("station", "station_alt"):            
            return state["color"] == state["required_color"]
        if goal == "gate":
            return state["gate_reached"]
        return False

    def _request_plan(self, state):
        targets = list(state["targets"])
        prompt = (
            "Plan a route to the exit. Return an ordered list of target IDs "
            "using only IDs from the state. If a gate is required and the "
            "current color is wrong, visit exactly one color station first. "
            "Both station and station_alt, if present, set the required color. "
            "Prefer station when reachable. If station is unreachable, use "
            "station_alt when reachable. Use reachable_targets to check the "
            "first active objective. Cross the required gate before the exit. "
            "Skip targets already achieved. "

            "Use each target ID at most once. "
            "Include exit exactly once, as the final item. "
            "Return JSON only, with one key named plan.\n"
            f"State: {json.dumps(state)}"
        )
        payload = {
            "model": self.model,
            "prompt": prompt,
            "stream": False,
            "format": {
                "type": "object",
                "properties": {
                    "plan": {
                        "type": "array",
                        "items": {"type": "string", "enum": targets},
                    }
                },
                "required": ["plan"],
            },
            "options": {"temperature": 0, "num_predict": 96},
        }
        request = Request(
            "http://127.0.0.1:11434/api/generate",
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )

        started = perf_counter()
        try:
            with urlopen(request, timeout=90) as response:
                result = json.load(response)
            plan = json.loads(result["response"])["plan"]

            if (
                not isinstance(plan, list)
                or not plan
                or any(not isinstance(goal, str) or goal not in targets for goal in plan)
                or len(set(plan)) != len(plan)
                or plan[-1] != "exit"
            ):
                raise ValueError(f"Piano non valido: {plan!r}")

            print(f"SLM | piano proposto: {plan} | latenza: {perf_counter() - started:.2f}s")
            return plan
        except (URLError, TimeoutError, KeyError, TypeError, ValueError) as error:
            print(f"SLM | uso euristica | latenza: {perf_counter() - started:.2f}s | {error}")
            return []