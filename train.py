"""
Train the cost-to-go network with Deep Approximate Value Iteration (DAVI),
the reinforcement-learning algorithm behind DeepCubeA (Agostinelli et al., 2019).

The agent never sees a human solution. Each iteration:

  1. Generate states by scrambling the solved cube k ~ U[0, K] random moves.
  2. Bellman target with a frozen target network J':
        y(s) = 0                                  if s is solved
        y(s) = min_a [ 1 + J'(A(s, a)) ]          otherwise
     (every move costs 1, so J(s) estimates moves-to-solve).
     The scramble depth k is also a valid upper bound on the true cost, so we
     use y(s) = min(y(s), k), which speeds up learning a lot on a CPU.
  3. Regress the online network J onto y with MSE.
  4. When the loss is low enough, copy J -> J' (the value-iteration step) and
     widen the scramble curriculum K.

Usage:
    python train.py --minutes 60            # train (resumes from the checkpoint)
    python train.py --minutes 60 --fresh    # start over
"""

from __future__ import annotations

import argparse
import copy
import os
import time

import numpy as np
import torch
import torch.nn.functional as F

import cube
from model import DEFAULT_WEIGHTS, CostToGoNet, load_model, save_model


def bellman_targets(target_net, states: np.ndarray, depths: np.ndarray) -> np.ndarray:
    n = len(states)
    children = cube.expand(states).reshape(-1, cube.NUM_STICKERS)
    with torch.no_grad():
        child_vals = target_net(torch.from_numpy(children)).clamp_min(0).numpy()
    child_vals[(children == cube.SOLVED_STATE).all(axis=1)] = 0.0
    targets = (1.0 + child_vals.reshape(n, cube.NUM_MOVES)).min(axis=1)
    targets = np.minimum(targets, depths.astype(np.float32))
    targets[(states == cube.SOLVED_STATE).all(axis=1)] = 0.0
    return targets.astype(np.float32)


def quick_eval(model, rng, depths=(5, 10, 15, 20), n=50) -> dict:
    """Greedy-policy solve rate at a few scramble depths (cheap progress signal)."""
    from solver import greedy_solve

    model.eval()
    out = {}
    for d in depths:
        ok = 0
        for _ in range(n):
            s = cube.apply_moves(cube.solved(), cube.random_scramble(d, rng))
            ok += greedy_solve(model, s, max_steps=3 * d).solved
        out[d] = ok / n
    return out


def train(args):
    torch.set_num_threads(args.threads)
    rng = np.random.default_rng(args.seed)
    torch.manual_seed(args.seed)

    meta = {"iterations": 0, "target_updates": 0, "max_depth": args.start_depth, "states_seen": 0}
    if os.path.exists(args.weights) and not args.fresh:
        model, meta = load_model(args.weights)
        print(f"Resuming from {args.weights}: {meta}")
    else:
        model = CostToGoNet()
        print("Starting from a randomly initialised network.")

    target_net = copy.deepcopy(model).eval()
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    opt_path = args.weights + ".optim"
    if os.path.exists(opt_path) and not args.fresh:
        optimizer.load_state_dict(torch.load(opt_path, weights_only=True))

    def checkpoint():
        # Weights (small, shipped with the app) and optimizer state (training only) are separate.
        save_model(model, args.weights, **meta)
        torch.save(optimizer.state_dict(), opt_path)

    deadline = time.time() + args.minutes * 60
    last_save = last_eval = time.time()
    losses: list[float] = []
    since_update = 0

    while time.time() < deadline:
        model.train()
        states, depths = cube.scramble_batch(args.batch_size, meta["max_depth"], rng)
        targets = bellman_targets(target_net, states, depths)

        pred = model(torch.from_numpy(states))
        loss = F.mse_loss(pred, torch.from_numpy(targets))
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        losses.append(loss.item())
        meta["iterations"] += 1
        meta["states_seen"] += args.batch_size
        since_update += 1

        # Value-iteration step: refresh the target network once J has fit J'.
        if since_update >= args.check_every:
            avg = float(np.mean(losses[-args.check_every:]))
            if avg < args.loss_threshold or since_update >= args.max_between_updates:
                target_net = copy.deepcopy(model).eval()
                meta["target_updates"] += 1
                meta["max_depth"] = min(args.max_depth, meta["max_depth"] + 1)
                since_update = 0
                print(f"  -> target network updated (#{meta['target_updates']}), "
                      f"curriculum max depth = {meta['max_depth']}")

        if meta["iterations"] % 100 == 0:
            print(f"iter {meta['iterations']:6d} | loss {np.mean(losses[-100:]):.4f} | "
                  f"K={meta['max_depth']} | mean target {targets.mean():.2f} | "
                  f"{(deadline - time.time()) / 60:.1f} min left", flush=True)

        if time.time() - last_eval > args.eval_every * 60:
            print("  greedy solve rate by scramble depth:", quick_eval(model, rng), flush=True)
            last_eval = time.time()

        if time.time() - last_save > 120:
            checkpoint()
            last_save = time.time()

    checkpoint()
    print(f"Saved {args.weights}: {meta}")
    print("Final greedy solve rate by scramble depth:", quick_eval(model, rng))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--minutes", type=float, default=60)
    p.add_argument("--weights", default=DEFAULT_WEIGHTS)
    p.add_argument("--fresh", action="store_true", help="ignore an existing checkpoint")
    p.add_argument("--batch-size", type=int, default=1000)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--start-depth", type=int, default=1)
    p.add_argument("--max-depth", type=int, default=30)
    p.add_argument("--check-every", type=int, default=200)
    p.add_argument("--loss-threshold", type=float, default=0.1)
    p.add_argument("--max-between-updates", type=int, default=1000)
    p.add_argument("--eval-every", type=float, default=10, help="minutes between quick evals")
    p.add_argument("--threads", type=int, default=max(1, (os.cpu_count() or 2) - 4))
    p.add_argument("--seed", type=int, default=0)
    train(p.parse_args())
