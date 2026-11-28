"""Rebuild training-history.json beside this file. Requires only warehouse_model.py."""

import json
from pathlib import Path

from warehouse_model import GOAL, MAP, SEED, START, greedy_route, legal_actions, route_cost, train


def export_history():
    actions = legal_actions(START)
    records = []
    for episode in train():
        route = greedy_route(episode.q)
        reached = route[-1] == GOAL
        records.append({
            "epsilon": episode.epsilon,
            "trainingCost": episode.cost,
            "evaluationCost": route_cost(route) if reached else None,
            "route": route,
            "startQ": [episode.q[START, action] for action in actions],
        })
    return {"map": MAP, "seed": SEED, "startActions": actions, "episodes": records}


if __name__ == "__main__":
    out = Path(__file__).with_name("training-history.json")
    data = json.dumps(export_history(), allow_nan=False, separators=(",", ":"))
    out.write_bytes((data + "\n").encode("utf-8"))
