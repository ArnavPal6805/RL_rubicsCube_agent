"""Correctness tests for the cube simulator, environment and solver plumbing."""

import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import cube  # noqa: E402


def test_every_move_has_correct_order():
    for m in cube.MOVES:
        s = cube.solved()
        order = 2 if m.endswith("2") else 4
        for i in range(order):
            s = cube.apply_move(s, m)
            assert cube.is_solved(s) == (i == order - 1), m


def test_inverse_moves():
    labels = np.arange(54)
    for i, m in enumerate(cube.MOVES):
        assert np.array_equal(labels[cube.PERMS[i]][cube.PERMS[cube.INVERSE_MOVE[i]]], labels), m


def test_moves_only_touch_their_layer_and_keep_centres():
    for i, m in enumerate(cube.MOVES):
        moved = np.flatnonzero(cube.PERMS[i] != np.arange(54))
        assert len(moved) == 20, m  # 8 on the face + 12 on the adjacent edges
        assert all(c not in moved for c in (4, 13, 22, 31, 40, 49)), m


def test_sexy_move_has_order_six():
    s = cube.solved()
    for k in range(1, 7):
        s = cube.apply_moves(s, "R U R' U'".split())
        assert cube.is_solved(s) == (k == 6)


def test_scramble_then_inverse_solves():
    rng = np.random.default_rng(0)
    for _ in range(50):
        sc = cube.random_scramble(25, rng)
        s = cube.apply_moves(cube.solved(), sc)
        assert cube.is_solved(cube.apply_moves(s, cube.invert_moves(sc)))


def test_against_kociemba():
    """Independent check: Kociemba's two-phase solver must solve our states."""
    kociemba = pytest.importorskip("kociemba")
    rng = np.random.default_rng(1)
    for _ in range(100):
        s = cube.apply_moves(cube.solved(), cube.random_scramble(30, rng))
        sol = kociemba.solve(cube.to_facelet_string(s)).split()
        assert cube.is_solved(cube.apply_moves(s, sol))


def test_batch_ops_match_single_ops():
    rng = np.random.default_rng(2)
    states, depths = cube.scramble_batch(64, 10, rng)
    assert ((states.reshape(64, 6, 9) >= 0).all())
    assert all((np.bincount(s, minlength=6) == 9).all() for s in states)
    children = cube.expand(states)
    for i in range(0, 64, 7):
        for a in range(18):
            assert np.array_equal(children[i, a], cube.apply_move(states[i], a))
    assert depths.min() >= 0 and depths.max() <= 10


def test_parse_moves():
    assert cube.parse_moves("R U2  F'") == ["R", "U2", "F'"]
    with pytest.raises(ValueError):
        cube.parse_moves("R X")


def test_env_step():
    gym = pytest.importorskip("gymnasium")  # noqa: F841
    from rubiks_env import RubiksEnv

    env = RubiksEnv(scramble_depth=1)
    obs, info = env.reset(seed=0)
    assert obs.shape == (324,)
    inverse = cube.invert_moves(info["scramble"])[0]
    _, reward, terminated, truncated, _ = env.step(cube.MOVE_INDEX[inverse])
    assert terminated and not truncated and reward == 0.0


def test_web_export_matches_pytorch(tmp_path):
    """export_web.py folds BatchNorm correctly and writes a loadable model for solver.js."""
    import json

    import torch

    from export_web import folded_layers, numpy_forward
    from model import CostToGoNet

    torch.manual_seed(0)
    model = CostToGoNet(h1=64, h2=32, blocks=2)
    # Give BatchNorm non-trivial running statistics, then switch to eval mode.
    model.train()
    with torch.no_grad():
        for _ in range(5):
            model(torch.from_numpy(cube.scramble_batch(256, 20, np.random.default_rng(1))[0]))
    model.eval()
    states = cube.scramble_batch(128, 20, np.random.default_rng(2))[0]
    with torch.no_grad():
        ref = model(torch.from_numpy(states)).numpy()
    assert np.abs(numpy_forward(folded_layers(model), states) - ref).max() < 1e-4

    static_model = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "static", "model")
    if os.path.exists(os.path.join(static_model, "manifest.json")):
        manifest = json.load(open(os.path.join(static_model, "manifest.json")))
        assert manifest["moves"] == cube.MOVES
        assert np.array_equal(np.array(manifest["perms"]), cube.PERMS)
        n_floats = sum(int(np.prod(t["shape"])) for t in manifest["tensors"])
        assert os.path.getsize(os.path.join(static_model, "weights.bin")) == 4 * n_floats
