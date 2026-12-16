"""End-to-end checks of the trained agent and the API (skipped if no weights)."""

import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import cube  # noqa: E402
from model import DEFAULT_WEIGHTS  # noqa: E402

pytestmark = pytest.mark.skipif(not os.path.exists(DEFAULT_WEIGHTS), reason="no trained weights")


@pytest.fixture(scope="module")
def model():
    from model import load_model

    return load_model()[0]


def test_search_solves_short_scrambles(model):
    from solver import bwas_solve

    rng = np.random.default_rng(7)
    for _ in range(5):
        s = cube.apply_moves(cube.solved(), cube.random_scramble(5, rng))
        r = bwas_solve(model, s, time_limit=30)
        assert r.solved and cube.is_solved(cube.apply_moves(s, r.moves))
        assert len(r.path_estimates) == len(r.moves) + 1 and r.path_estimates[-1] == 0


def test_api_solve():
    from fastapi.testclient import TestClient

    import main

    client = TestClient(main.app)
    assert client.get("/api/health").json()["model_loaded"]
    assert client.get("/").status_code == 200
    assert client.get("/solver.js").status_code == 200
    assert client.get("/model/manifest.json").status_code == 200
    assert client.post("/solve", json={"scramble_alg": "R X"}).status_code == 400

    data = client.post("/solve", json={"scramble_alg": "R U F' L2"}).json()
    assert data["status"] == "success"
    s = cube.apply_moves(cube.solved(), "R U F' L2".split())
    assert cube.is_solved(cube.apply_moves(s, data["sequence"]))
