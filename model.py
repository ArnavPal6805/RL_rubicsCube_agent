"""Cost-to-go network J(s): estimated number of moves needed to solve state s."""

from __future__ import annotations

import os

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from cube import NUM_COLORS, NUM_STICKERS

DEFAULT_WEIGHTS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "weights", "cost_to_go.pt")


class ResBlock(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.fc1 = nn.Linear(dim, dim)
        self.bn1 = nn.BatchNorm1d(dim)
        self.fc2 = nn.Linear(dim, dim)
        self.bn2 = nn.BatchNorm1d(dim)

    def forward(self, x):
        h = F.relu(self.bn1(self.fc1(x)))
        h = self.bn2(self.fc2(h))
        return F.relu(x + h)


class CostToGoNet(nn.Module):
    """DeepCubeA-style network (smaller, so it trains on a CPU)."""

    def __init__(self, h1: int = 768, h2: int = 384, blocks: int = 3):
        super().__init__()
        self.config = {"h1": h1, "h2": h2, "blocks": blocks}
        self.fc1 = nn.Linear(NUM_STICKERS * NUM_COLORS, h1)
        self.bn1 = nn.BatchNorm1d(h1)
        self.fc2 = nn.Linear(h1, h2)
        self.bn2 = nn.BatchNorm1d(h2)
        self.blocks = nn.Sequential(*[ResBlock(h2) for _ in range(blocks)])
        self.out = nn.Linear(h2, 1)

    def forward(self, states: torch.Tensor) -> torch.Tensor:
        """states: (N, 54) integer colours -> (N,) cost-to-go estimates."""
        x = F.one_hot(states.long(), NUM_COLORS).float().flatten(1)
        x = F.relu(self.bn1(self.fc1(x)))
        x = F.relu(self.bn2(self.fc2(x)))
        x = self.blocks(x)
        return self.out(x).squeeze(-1)


@torch.no_grad()
def evaluate(model: nn.Module, states: np.ndarray, batch_size: int = 8192) -> np.ndarray:
    """Cost-to-go for a numpy batch of states, with solved states forced to 0."""
    from cube import SOLVED_STATE

    out = np.empty(len(states), dtype=np.float32)
    for i in range(0, len(states), batch_size):
        chunk = torch.from_numpy(states[i:i + batch_size])
        out[i:i + batch_size] = model(chunk).numpy()
    out[(states == SOLVED_STATE).all(axis=1)] = 0.0
    return np.maximum(out, 0.0)


def save_model(model: CostToGoNet, path: str = DEFAULT_WEIGHTS, **meta) -> None:
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    torch.save({"config": model.config, "state_dict": model.state_dict(), "meta": meta}, path)


def load_model(path: str = DEFAULT_WEIGHTS) -> tuple[CostToGoNet, dict]:
    ckpt = torch.load(path, map_location="cpu", weights_only=True)
    model = CostToGoNet(**ckpt["config"])
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    meta = dict(ckpt.get("meta", {}))
    meta.pop("optimizer", None)
    return model, meta
