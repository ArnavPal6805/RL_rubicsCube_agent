"""
Optional Python server for the RL Rubik's cube agent.

The website itself needs no server: it runs the agent in the browser
(static/solver.js). This server serves the same site locally and also exposes the
agent as an HTTP API (POST /solve) for scripts and experiments.

    uvicorn main:app          # then open http://127.0.0.1:8000
"""

from __future__ import annotations

import os
import threading

import numpy as np
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

import cube
from model import DEFAULT_WEIGHTS, evaluate, load_model
from solver import bwas_solve, greedy_solve

TIME_LIMIT = float(os.environ.get("SOLVER_TIME_LIMIT", "30"))
MAX_NODES = int(os.environ.get("SOLVER_MAX_NODES", "1500000"))
ALLOWED_ORIGINS = os.environ.get(
    "ALLOWED_ORIGINS", "http://127.0.0.1:8000,http://localhost:8000").split(",")

app = FastAPI(title="Rubik's Cube RL Agent API")
app.add_middleware(
    CORSMiddleware,
    allow_origins=ALLOWED_ORIGINS,
    allow_methods=["GET", "POST", "OPTIONS"],
    allow_headers=["Content-Type"],
)

if os.path.exists(DEFAULT_WEIGHTS):
    MODEL, MODEL_META = load_model(DEFAULT_WEIGHTS)
    print(f"Loaded cost-to-go network: {MODEL_META}")
else:
    MODEL, MODEL_META = None, {}
    print(f"WARNING: {DEFAULT_WEIGHTS} not found. Run `python train.py` first.")

# Searches are CPU and memory heavy: run one at a time.
SOLVE_LOCK = threading.Lock()


class SolveRequest(BaseModel):
    scramble_alg: str = Field("", description="Moves applied to a solved cube, e.g. \"R U2 F'\"")


@app.get("/api/health")
def health():
    return {"model_loaded": MODEL is not None, "model": MODEL_META,
            "time_limit_s": TIME_LIMIT, "max_nodes": MAX_NODES}


@app.post("/solve")
def solve_endpoint(req: SolveRequest):
    if MODEL is None:
        raise HTTPException(503, "Model weights not found on the server. Run train.py.")
    try:
        scramble = cube.parse_moves(req.scramble_alg)
    except ValueError as e:
        raise HTTPException(400, str(e))

    state = cube.apply_moves(cube.solved(), scramble)
    initial_estimate = float(evaluate(MODEL, state[None])[0])

    with SOLVE_LOCK:
        result = greedy_solve(MODEL, state)
        if not result.solved:
            fallback = bwas_solve(MODEL, state, time_limit=TIME_LIMIT, max_nodes=MAX_NODES)
            fallback.seconds += result.seconds
            result = fallback

    if not result.solved:
        return {
            "status": "failed",
            "message": f"The agent did not find a solution within {TIME_LIMIT:.0f}s "
                       f"({result.nodes_generated:,} states searched).",
            "initial_estimate": round(initial_estimate, 2),
            "nodes_expanded": result.nodes_expanded,
            "nodes_generated": result.nodes_generated,
            "seconds": round(result.seconds, 2),
            "sequence": [],
            "steps": [],
        }

    # Sanity check: the solution must actually solve the cube.
    assert cube.is_solved(cube.apply_moves(state, result.moves))

    est = result.path_estimates
    steps = [
        {"step": i + 1, "move": m, "estimate_before": est[i], "estimate_after": est[i + 1]}
        for i, m in enumerate(result.moves)
    ]
    return {
        "status": "success",
        "method": result.method,
        "sequence": result.moves,
        "steps": steps,
        "initial_estimate": round(initial_estimate, 2),
        "solution_length": len(result.moves),
        "scramble_length": len(scramble),
        "nodes_expanded": result.nodes_expanded,
        "nodes_generated": result.nodes_generated,
        "seconds": round(result.seconds, 2),
    }


# Serve the frontend (index.html, solver.js, model/) from the site root. Mounted last so the
# API routes above take precedence.
app.mount("/", StaticFiles(directory=os.path.join(os.path.dirname(__file__), "static"), html=True),
          name="static")


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("main:app", host="127.0.0.1", port=8000, reload=False)
