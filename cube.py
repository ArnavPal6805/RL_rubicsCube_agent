"""
Vectorised 3x3x3 Rubik's cube simulator.

State representation
--------------------
A state is a length-54 uint8 array of sticker colours (0..5), in the standard
"URFDLB" facelet order used by Kociemba's facelet strings:

    0-8   U (white)    viewed from above, back row first
    9-17  R (red)      viewed from the right, top row first
    18-26 F (green)    viewed from the front, top row first
    27-35 D (yellow)   viewed from below, front row first
    36-44 L (orange)   viewed from the left, top row first
    45-53 B (blue)     viewed from the back, top row first

Colour c means "the colour of face c's centre", so the solved state is
[0]*9 + [1]*9 + ... + [5]*9.

The move permutations are *derived from 3D geometry* (rotating sticker
positions with rotation matrices) rather than written by hand, which is what
makes them trustworthy. tests/test_cube.py cross-checks them against the
independent Kociemba two-phase solver.
"""

from __future__ import annotations

import numpy as np

FACES = "URFDLB"
# Outward normal of each face: x = right, y = up, z = front.
FACE_NORMALS = {
    "U": (0, 1, 0),
    "R": (1, 0, 0),
    "F": (0, 0, 1),
    "D": (0, -1, 0),
    "L": (-1, 0, 0),
    "B": (0, 0, -1),
}

# Action set: the 18 half-turn-metric moves.
MOVES = [f + s for f in "UDFBLR" for s in ("", "'", "2")]
MOVE_INDEX = {m: i for i, m in enumerate(MOVES)}
NUM_MOVES = len(MOVES)
NUM_STICKERS = 54
NUM_COLORS = 6

SOLVED_STATE = np.repeat(np.arange(6, dtype=np.uint8), 9)


def _sticker_geometry():
    """(position, normal) of each of the 54 stickers, in URFDLB facelet order."""
    stickers = []
    for face in FACES:
        normal = FACE_NORMALS[face]
        for r in range(3):
            for c in range(3):
                if face == "U":
                    pos = (c - 1, 1, r - 1)
                elif face == "R":
                    pos = (1, 1 - r, 1 - c)
                elif face == "F":
                    pos = (c - 1, 1 - r, 1)
                elif face == "D":
                    pos = (c - 1, -1, 1 - r)
                elif face == "L":
                    pos = (-1, 1 - r, c - 1)
                else:  # B
                    pos = (1 - c, 1 - r, -1)
                stickers.append((pos, normal))
    return stickers


def _rotation_matrix(axis, quarter_turns_ccw):
    """Integer rotation matrix about an axis-aligned unit vector (right-hand rule)."""
    x, y, z = axis
    k = np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]])
    eye = np.eye(3, dtype=int)
    # Rodrigues' formula at 90 degrees (sin = 1, cos = 0): R = I + K + K^2
    one_turn = eye + k + k @ k
    out = eye
    for _ in range(quarter_turns_ccw % 4):
        out = one_turn @ out
    return out


def _build_permutations():
    stickers = _sticker_geometry()
    lookup = {(tuple(p), tuple(n)): i for i, (p, n) in enumerate(stickers)}
    perms = np.zeros((NUM_MOVES, NUM_STICKERS), dtype=np.int64)
    for m_idx, move in enumerate(MOVES):
        face = move[0]
        normal = np.array(FACE_NORMALS[face])
        # A clockwise turn (looking at the face) is a -90deg rotation about its outward normal.
        cw_turns = {"": 1, "'": 3, "2": 2}[move[1:]]
        rot = _rotation_matrix(normal, -cw_turns)
        perm = np.arange(NUM_STICKERS)
        for src, (p, n) in enumerate(stickers):
            if np.dot(p, normal) == 1:  # sticker lies in the turning layer
                new_p = tuple(int(v) for v in rot @ np.array(p))
                new_n = tuple(int(v) for v in rot @ np.array(n))
                dst = lookup[(new_p, new_n)]
                perm[dst] = src  # new_state[dst] = old_state[src]
        perms[m_idx] = perm
    return perms


# PERMS[m] is the gather index: next_state = state[PERMS[m]].
PERMS = _build_permutations()
INVERSE_MOVE = np.array([MOVE_INDEX[m[0] + {"": "'", "'": "", "2": "2"}[m[1:]]] for m in MOVES])
MOVE_FACE = np.array(["UDFBLR".index(m[0]) for m in MOVES])


# ----------------------------------------------------------------------------
# Single-state helpers
# ----------------------------------------------------------------------------

def solved() -> np.ndarray:
    return SOLVED_STATE.copy()


def apply_move(state: np.ndarray, move: int | str) -> np.ndarray:
    if isinstance(move, str):
        move = MOVE_INDEX[move]
    return state[PERMS[move]]


def apply_moves(state: np.ndarray, moves) -> np.ndarray:
    for m in moves:
        state = apply_move(state, m)
    return state


def is_solved(state: np.ndarray) -> bool:
    return bool(np.array_equal(state, SOLVED_STATE))


def parse_moves(alg: str) -> list[str]:
    """Parse a move string such as "R U2 F' D". Raises ValueError on bad tokens."""
    out = []
    for tok in alg.replace(",", " ").split():
        tok = tok.replace("’", "'").replace("2'", "2")
        if tok not in MOVE_INDEX:
            raise ValueError(f"Unsupported move '{tok}'. Allowed: {' '.join(MOVES)}")
        out.append(tok)
    return out


def invert_moves(moves: list[str]) -> list[str]:
    return [MOVES[INVERSE_MOVE[MOVE_INDEX[m]]] for m in reversed(moves)]


def random_scramble(length: int, rng: np.random.Generator | None = None) -> list[str]:
    """Random scramble that never turns the same face twice in a row."""
    rng = rng or np.random.default_rng()
    moves: list[str] = []
    last_face = -1
    while len(moves) < length:
        m = int(rng.integers(NUM_MOVES))
        if MOVE_FACE[m] == last_face:
            continue
        moves.append(MOVES[m])
        last_face = MOVE_FACE[m]
    return moves


def to_facelet_string(state: np.ndarray) -> str:
    return "".join(FACES[c] for c in state)


def from_facelet_string(s: str) -> np.ndarray:
    return np.array([FACES.index(ch) for ch in s], dtype=np.uint8)


# ----------------------------------------------------------------------------
# Batched helpers (used by training and search)
# ----------------------------------------------------------------------------

def expand(states: np.ndarray) -> np.ndarray:
    """All 18 children of each state. (N, 54) -> (N, 18, 54)."""
    return states[:, PERMS]


def scramble_batch(n: int, max_depth: int, rng: np.random.Generator,
                   min_depth: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """n states, state i scrambled by depth_i ~ U[min_depth, max_depth] random moves."""
    depths = rng.integers(min_depth, max_depth + 1, size=n)
    states = np.tile(SOLVED_STATE, (n, 1))
    rows = np.arange(n)[:, None]
    for step in range(max_depth):
        active = depths > step
        if not active.any():
            break
        moves = rng.integers(NUM_MOVES, size=n)
        moved = states[rows, PERMS[moves]]
        states = np.where(active[:, None], moved, states)
    return states, depths
