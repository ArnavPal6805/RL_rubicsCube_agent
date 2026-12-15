"""
Benchmark the trained agent on random scrambles.

    python evaluate.py                         # default depths, 20 cubes each
    python evaluate.py --depths 10 20 --n 50 --time-limit 60
"""

import argparse
import time

import numpy as np

import cube
from model import DEFAULT_WEIGHTS, load_model
from solver import bwas_solve, greedy_solve


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--weights", default=DEFAULT_WEIGHTS)
    p.add_argument("--depths", type=int, nargs="+", default=[5, 10, 15, 20, 25])
    p.add_argument("--n", type=int, default=20)
    p.add_argument("--time-limit", type=float, default=30)
    p.add_argument("--max-nodes", type=int, default=1_500_000)
    p.add_argument("--seed", type=int, default=123)
    args = p.parse_args()

    model, meta = load_model(args.weights)
    print(f"Model: {meta}")
    rng = np.random.default_rng(args.seed)

    print(f"\n{'depth':>5} | {'greedy':>7} | {'agent (greedy+A*)':>17} | {'avg len':>7} | {'avg s':>6} | {'max s':>6}")
    for d in args.depths:
        greedy_ok = solved = 0
        lengths, times = [], []
        for _ in range(args.n):
            sc = cube.random_scramble(d, rng)
            s = cube.apply_moves(cube.solved(), sc)
            t0 = time.time()
            r = greedy_solve(model, s)
            greedy_ok += r.solved
            if not r.solved:
                r = bwas_solve(model, s, time_limit=args.time_limit, max_nodes=args.max_nodes)
            times.append(time.time() - t0)
            if r.solved:
                assert cube.is_solved(cube.apply_moves(s, r.moves))
                solved += 1
                lengths.append(len(r.moves))
        print(f"{d:>5} | {greedy_ok / args.n:>7.0%} | {solved / args.n:>17.0%} | "
              f"{np.mean(lengths) if lengths else float('nan'):>7.1f} | {np.mean(times):>6.1f} | {max(times):>6.1f}",
              flush=True)


if __name__ == "__main__":
    main()
