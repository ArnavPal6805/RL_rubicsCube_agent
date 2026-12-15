"""
Solvers that use the learned cost-to-go network J(s).

* greedy_solve:  the pure learned policy, pi(s) = argmin_a [1 + J(A(s, a))].
* bwas_solve:    batch weighted A* search (DeepCubeA), f(n) = weight * g(n) + J(n).
                 This is what makes the agent reliable on hard scrambles.
"""

from __future__ import annotations

import heapq
import time
from dataclasses import dataclass, field

import numpy as np

import cube
from model import evaluate


@dataclass
class SolveResult:
    solved: bool
    moves: list[str]
    nodes_expanded: int = 0
    nodes_generated: int = 0
    seconds: float = 0.0
    method: str = ""
    path_estimates: list[float] = field(default_factory=list)  # J(s) along the solution


def _path_estimates(model, start: np.ndarray, moves: list[str]) -> list[float]:
    states = [start]
    for m in moves:
        states.append(cube.apply_move(states[-1], m))
    return [round(float(v), 2) for v in evaluate(model, np.stack(states))]


def greedy_solve(model, state: np.ndarray, max_steps: int = 60) -> SolveResult:
    """Follow the greedy policy induced by the value function (no search)."""
    t0 = time.time()
    s = state.copy()
    moves: list[str] = []
    seen = {s.tobytes()}
    for _ in range(max_steps):
        if cube.is_solved(s):
            break
        children = cube.expand(s[None])[0]
        values = evaluate(model, children)
        # Do not revisit states: that is how a greedy policy gets stuck in loops.
        for a in np.argsort(values):
            if children[a].tobytes() not in seen:
                break
        s = children[a]
        seen.add(s.tobytes())
        moves.append(cube.MOVES[a])
    solved = cube.is_solved(s)
    return SolveResult(solved, moves if solved else [], len(moves), len(moves) * 18,
                       time.time() - t0, "greedy",
                       _path_estimates(model, state, moves) if solved else [])


def bwas_solve(model, state: np.ndarray, weight: float = 0.6, batch_size: int = 1000,
               max_nodes: int = 2_000_000, time_limit: float = 30.0) -> SolveResult:
    """Batch weighted A* guided by the cost-to-go network."""
    t0 = time.time()
    if cube.is_solved(state):
        return SolveResult(True, [], method="bwas", path_estimates=[0.0])

    # Node arrays (index = node id).
    node_state = [state.copy()]
    node_parent = [-1]
    node_move = [-1]
    node_g = [0]
    best_g = {state.tobytes(): 0}

    h0 = float(evaluate(model, state[None])[0])
    heap = [(h0, 0, 0)]  # (f, tie-breaker, node id)
    counter = 1
    expanded = 0
    goal = -1

    while heap and goal < 0:
        if time.time() - t0 > time_limit or len(node_state) > max_nodes:
            break
        # Pop a batch of the best open nodes.
        batch = []
        while heap and len(batch) < batch_size:
            _, _, nid = heapq.heappop(heap)
            if node_g[nid] == best_g[node_state[nid].tobytes()]:  # skip stale entries
                batch.append(nid)
        if not batch:
            break
        expanded += len(batch)

        parents = np.stack([node_state[i] for i in batch])
        children = cube.expand(parents).reshape(-1, cube.NUM_STICKERS)

        new_ids, new_states = [], []
        for k, child in enumerate(children):
            p = batch[k // cube.NUM_MOVES]
            a = k % cube.NUM_MOVES
            # Skip turning the same face twice in a row (always redundant).
            if node_move[p] >= 0 and cube.MOVE_FACE[a] == cube.MOVE_FACE[node_move[p]]:
                continue
            g = node_g[p] + 1
            key = child.tobytes()
            if best_g.get(key, 1 << 30) <= g:
                continue
            best_g[key] = g
            nid = len(node_state)
            node_state.append(child)
            node_parent.append(p)
            node_move.append(a)
            node_g.append(g)
            if cube.is_solved(child):
                goal = nid
                break
            new_ids.append(nid)
            new_states.append(child)

        if goal >= 0 or not new_ids:
            continue
        h = evaluate(model, np.stack(new_states))
        for nid, hv in zip(new_ids, h):
            heapq.heappush(heap, (weight * node_g[nid] + float(hv), counter, nid))
            counter += 1

    seconds = time.time() - t0
    if goal < 0:
        return SolveResult(False, [], expanded, len(node_state), seconds, "bwas")

    moves = []
    n = goal
    while node_parent[n] >= 0:
        moves.append(cube.MOVES[node_move[n]])
        n = node_parent[n]
    moves.reverse()
    return SolveResult(True, moves, expanded, len(node_state), seconds, "bwas",
                       _path_estimates(model, state, moves))


def solve(model, state: np.ndarray, time_limit: float = 30.0) -> SolveResult:
    """Try the fast greedy policy first, fall back to weighted A* search."""
    result = greedy_solve(model, state)
    if result.solved:
        return result
    remaining = max(1.0, time_limit - result.seconds)
    out = bwas_solve(model, state, time_limit=remaining)
    out.seconds += result.seconds
    return out
