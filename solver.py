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


def bwas_solve(model, state: np.ndarray, weight: float = 0.2, batch_size: int = 2000,
               max_nodes: int = 2_000_000, time_limit: float = 30.0) -> SolveResult:
    """Batch weighted A* guided by the cost-to-go network."""
    t0 = time.time()
    if cube.is_solved(state):
        return SolveResult(True, [], method="bwas", path_estimates=[0.0])

    # Node storage in preallocated, growable numpy arrays (index = node id). This keeps
    # memory to a few hundred bytes per node, which matters on small servers.
    cap = 1 << 16
    node_state = np.empty((cap, cube.NUM_STICKERS), dtype=np.uint8)
    node_parent = np.empty(cap, dtype=np.int32)
    node_move = np.empty(cap, dtype=np.int8)
    node_g = np.empty(cap, dtype=np.int16)
    node_state[0], node_parent[0], node_move[0], node_g[0] = state, -1, -1, 0
    n_nodes = 1
    index = {state.tobytes(): 0}  # state -> node id

    h0 = float(evaluate(model, state[None])[0])
    heap = [(h0, 0, 0, 0)]  # (f, tie-breaker, node id, g when pushed)
    counter = 1
    expanded = 0
    goal = -1
    move_face = cube.MOVE_FACE

    while heap and goal < 0:
        if time.time() - t0 > time_limit or n_nodes > max_nodes:
            break
        # Pop a batch of the best open nodes, skipping entries made stale by a shorter path.
        batch = []
        while heap and len(batch) < batch_size:
            _, _, nid, g = heapq.heappop(heap)
            if g == node_g[nid]:
                batch.append(nid)
        if not batch:
            break
        expanded += len(batch)
        batch = np.array(batch)

        children = cube.expand(node_state[batch]).reshape(-1, cube.NUM_STICKERS)
        parent_of = np.repeat(batch, cube.NUM_MOVES)
        move_of = np.tile(np.arange(cube.NUM_MOVES), len(batch))
        # Skip turning the same face twice in a row (always redundant).
        prev = node_move[parent_of]
        keep = (prev < 0) | (move_face[move_of] != move_face[np.maximum(prev, 0)])
        children, parent_of, move_of = children[keep], parent_of[keep], move_of[keep]
        child_g = node_g[parent_of] + 1
        solved_mask = (children == cube.SOLVED_STATE).all(axis=1)

        if n_nodes + len(children) > cap:
            cap = max(cap * 2, n_nodes + len(children))
            node_state = np.resize(node_state, (cap, cube.NUM_STICKERS))
            node_parent = np.resize(node_parent, cap)
            node_move = np.resize(node_move, cap)
            node_g = np.resize(node_g, cap)

        open_ids, open_rows = [], []
        for k in range(len(children)):
            key = children[k].tobytes()
            g = int(child_g[k])
            nid = index.get(key)
            if nid is None:
                nid = n_nodes
                n_nodes += 1
                index[key] = nid
                node_state[nid] = children[k]
            elif node_g[nid] <= g:
                continue
            node_parent[nid], node_move[nid], node_g[nid] = parent_of[k], move_of[k], g
            if solved_mask[k]:
                goal = nid
                break
            open_ids.append(nid)
            open_rows.append(k)

        if goal >= 0 or not open_ids:
            continue
        h = evaluate(model, children[open_rows])
        for nid, hv in zip(open_ids, h):
            g = int(node_g[nid])
            heapq.heappush(heap, (weight * g + float(hv), counter, nid, g))
            counter += 1

    seconds = time.time() - t0
    if goal < 0:
        return SolveResult(False, [], expanded, n_nodes, seconds, "bwas")

    moves = []
    n = goal
    while node_parent[n] >= 0:
        moves.append(cube.MOVES[node_move[n]])
        n = node_parent[n]
    moves.reverse()
    return SolveResult(True, moves, expanded, n_nodes, seconds, "bwas",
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
