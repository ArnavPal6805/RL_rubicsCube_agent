"""
Export the trained cost-to-go network for the in-browser solver (static/solver.js).

    python export_web.py                    # weights/cost_to_go.pt -> static/model/

BatchNorm layers are folded into the preceding Linear layers, so the browser only
needs matrix multiplies, adds and ReLUs. Writes:

    static/model/manifest.json   layer shapes, move names, move permutations
    static/model/weights.bin     float32 weights, in manifest order
"""

import argparse
import json
import os

import numpy as np
import torch

import cube
from model import DEFAULT_WEIGHTS, load_model

OUT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "static", "model")


def fold(linear, bn):
    """Linear followed by eval-mode BatchNorm -> one equivalent (W, b), W as (in, out)."""
    scale = (bn.weight / torch.sqrt(bn.running_var + bn.eps)).detach()
    w = linear.weight.detach() * scale[:, None]
    b = (linear.bias.detach() - bn.running_mean) * scale + bn.bias.detach()
    return w.T.contiguous().numpy(), b.numpy()


def folded_layers(model):
    """[(name, W, b)] in forward order."""
    layers = [("fc1",) + fold(model.fc1, model.bn1), ("fc2",) + fold(model.fc2, model.bn2)]
    for i, blk in enumerate(model.blocks):
        layers.append((f"block{i}.fc1",) + fold(blk.fc1, blk.bn1))
        layers.append((f"block{i}.fc2",) + fold(blk.fc2, blk.bn2))
    layers.append(("out", model.out.weight.detach().T.contiguous().numpy(), model.out.bias.detach().numpy()))
    return layers


def numpy_forward(layers, states):
    """Reference forward pass with the folded layers (mirrors static/solver.js)."""
    relu = lambda v: np.maximum(v, 0)  # noqa: E731
    x = np.eye(6, dtype=np.float32)[states].reshape(len(states), -1)
    w = {name: (W, b) for name, W, b in layers}
    x = relu(x @ w["fc1"][0] + w["fc1"][1])
    x = relu(x @ w["fc2"][0] + w["fc2"][1])
    i = 0
    while f"block{i}.fc1" in w:
        h = relu(x @ w[f"block{i}.fc1"][0] + w[f"block{i}.fc1"][1])
        h = h @ w[f"block{i}.fc2"][0] + w[f"block{i}.fc2"][1]
        x = relu(x + h)
        i += 1
    return (x @ w["out"][0] + w["out"][1])[:, 0]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--weights", default=DEFAULT_WEIGHTS)
    p.add_argument("--out", default=OUT_DIR)
    args = p.parse_args()

    model, meta = load_model(args.weights)
    layers = folded_layers(model)

    # Check the folded network reproduces the PyTorch model.
    states = cube.scramble_batch(512, 25, np.random.default_rng(0))[0]
    with torch.no_grad():
        ref = model(torch.from_numpy(states)).numpy()
    err = np.abs(numpy_forward(layers, states) - ref).max()
    assert err < 1e-3, f"BatchNorm folding mismatch: {err}"

    os.makedirs(args.out, exist_ok=True)
    manifest = {"meta": {k: v for k, v in meta.items() if isinstance(v, (int, float, str))},
                "moves": cube.MOVES, "perms": cube.PERMS.tolist(),
                "num_blocks": len(model.blocks), "tensors": []}
    offset = 0
    with open(os.path.join(args.out, "weights.bin"), "wb") as f:
        for name, W, b in layers:
            for suffix, arr in (("W", W), ("b", b)):
                arr = np.ascontiguousarray(arr, dtype="<f4")
                manifest["tensors"].append({"name": f"{name}.{suffix}", "shape": list(arr.shape),
                                            "offset": offset})
                f.write(arr.tobytes())
                offset += arr.size
    with open(os.path.join(args.out, "manifest.json"), "w") as f:
        json.dump(manifest, f)
    print(f"Exported {offset:,} floats to {args.out} (max fold error {err:.2e})")


if __name__ == "__main__":
    main()
