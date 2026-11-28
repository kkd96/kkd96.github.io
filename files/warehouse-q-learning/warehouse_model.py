"""A reproducible tabular Q-learning example for a delivery robot (Python 3.9+).

Rows and columns start at zero in the top-left corner. Movement is restricted
to adjacent traversable cells. Entering a slow cell (~) costs four time units.
Entering any other cell, including the destination, costs one time unit.
"""

from dataclasses import dataclass
import heapq
import random


MAP = (
    ".##.##",
    "......",
    "S~..~G",
    "..##..",
)
START = (2, 0)
GOAL = (2, 5)
ACTIONS = {"up": (-1, 0), "right": (0, 1), "down": (1, 0), "left": (0, -1)}
ALPHA = 0.5
SEED = 42
EPISODES = 240
Cell = tuple[int, int]
QTable = dict[tuple[Cell, str], float]


def move(cell, action):
    dr, dc = ACTIONS[action]
    return cell[0] + dr, cell[1] + dc


def legal_actions(cell):
    if cell == GOAL:
        return []
    result = []
    for action in ACTIONS:
        r, c = move(cell, action)
        if 0 <= r < len(MAP) and 0 <= c < len(MAP[r]) and MAP[r][c] != "#":
            result.append(action)
    return result


def entry_cost(cell):
    r, c = cell
    return 4 if MAP[r][c] == "~" else 1


def route_cost(route):
    """Elapsed travel time, excluding the initial cell."""
    return sum(entry_cost(cell) for cell in route[1:])


@dataclass(frozen=True)
class Step:
    state: Cell
    action: str
    next_state: Cell
    reward: int
    explored: bool
    old_q: float
    target: float
    new_q: float


@dataclass(frozen=True)
class Episode:
    number: int
    epsilon: float
    steps: tuple[Step, ...]
    q: QTable

    @property
    def trajectory(self):
        return (START,) + tuple(s.next_state for s in self.steps)

    @property
    def cost(self):
        return -sum(s.reward for s in self.steps)


def train(seed=SEED, episodes=EPISODES):
    """Learn from observed rewards, saving each transition and end-of-episode Q.

    Q starts at zero, gamma is one, and each episode starts at S and ends
    upon arriving at G. Both exploration and greedy tie-breaking use the
    local seeded random generator.
    """
    rng = random.Random(seed)
    q = {}
    for r, row in enumerate(MAP):
        for c, tile in enumerate(row):
            if tile != "#":
                for a in legal_actions((r, c)):
                    q[((r, c), a)] = 0.0
    history = []
    for number in range(1, episodes + 1):
        cell = START
        steps = []
        epsilon = max(0.05, 0.5 * 0.98 ** (number - 1))
        while cell != GOAL:
            actions = legal_actions(cell)
            explored = rng.random() < epsilon
            if explored:
                action = rng.choice(actions)
            else:
                best = max(q[cell, a] for a in actions)
                action = rng.choice([a for a in actions if q[cell, a] == best])
            nxt = move(cell, action)
            reward = -entry_cost(nxt)
            future = max((q[nxt, a] for a in legal_actions(nxt)), default=0.0)
            old_q = q[cell, action]
            target = reward + future
            new_q = old_q + ALPHA * (target - old_q)
            q[cell, action] = new_q
            steps.append(Step(cell, action, nxt, reward, explored, old_q, target, new_q))
            cell = nxt
        history.append(Episode(number, epsilon, tuple(steps), q.copy()))
    return history


def greedy_route(q):
    """Return the greedy rollout. An unfinished route ends at a repeated cell.

    Evaluation uses no exploration. Exact ties follow the order in ACTIONS.
    """
    route = [START]
    seen = {START}
    while route[-1] != GOAL:
        cell = route[-1]
        action = max(legal_actions(cell), key=lambda a: q[cell, a])
        nxt = move(cell, action)
        route.append(nxt)
        if nxt in seen:
            break
        seen.add(nxt)
    return tuple(route)


def shortest_route():
    """Compute a reference route with known costs, independently of training."""
    distances = {START: 0}
    previous = {}
    queue = [(0, START)]
    while queue:
        cost, cell = heapq.heappop(queue)
        if cell == GOAL:
            route = [cell]
            while route[-1] != START:
                route.append(previous[route[-1]])
            return tuple(reversed(route))
        if cost != distances[cell]:
            continue
        for action in legal_actions(cell):
            nxt = move(cell, action)
            total = cost + entry_cost(nxt)
            if total < distances.get(nxt, float("inf")):
                distances[nxt] = total
                previous[nxt] = cell
                heapq.heappush(queue, (total, nxt))
    raise ValueError("Destination is unreachable.")


if __name__ == "__main__":
    episodes = train()
    route = greedy_route(episodes[-1].q)
    reference = shortest_route()
    print(f"Training episodes: {len(episodes)} (seed {SEED})")
    print(f"Greedy route: {route} | time: {route_cost(route)}")
    print(f"Dijkstra route: {reference} | time: {route_cost(reference)}")
    assert route == reference
