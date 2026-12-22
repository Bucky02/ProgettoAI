def choose_goal(state):
    """Sceglie il prossimo bersaglio in base allo stato del livello."""
    required_color = state["required_color"]

    if required_color is None or state["gate_reached"]:
        return "exit"
    if state["color"] == required_color:
        return "gate"
    return "station"


def valid_goal(goal, state):
    """Controlla che il bersaglio esista e rispetti i prerequisiti."""
    if not isinstance(goal, str) or goal not in state["targets"]:
        return False

    if goal == "gate":
        return state["color"] == state["required_color"]

    if goal == "exit":
        return state["required_color"] is None or state["gate_reached"]

    return True


def choose_reachable_goal(state):
    goal = choose_goal(state)
    reachable = state["reachable_targets"]

    if goal == "station" and goal not in reachable and "station_alt" in reachable:
        return "station_alt"

    return goal


choose_reachable_goal.uses_reachability = True