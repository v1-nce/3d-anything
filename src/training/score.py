import numpy as np
import torch
import trimesh
from scipy.spatial import cKDTree

from src.mesh import surface

CLOSE = 0.01


def compare_shapes(predicted, correct, in_sight):
    """Score a shape made of dots against the correct one, where 0.01 is 1% of its length.

    "distance" is the average gap to the nearest dot, in both directions. "close" is the share of
    the two shapes that match within 1%, known as the F-score. "front" and "back" are the gaps at
    the correct dots that the picture shows and hides.
    """
    extra = torch.from_numpy(cKDTree(correct).query(predicted, workers=-1)[0])
    missing = torch.from_numpy(cKDTree(predicted).query(correct, workers=-1)[0])

    right = (extra < CLOSE).double().mean()
    found = (missing < CLOSE).double().mean()

    return {
        "distance": (extra.mean() + missing.mean()) / 2,
        "close": 2 * right * found / (right + found).clamp(min=1e-9),
        "front": missing[in_sight].mean(),
        "back": missing[~in_sight].mean(),
    }


def mesh_points(chance, count):
    is_empty = chance.max() <= 0.5
    if is_empty:
        return torch.zeros(1, 3, device=chance.device)

    mesh = surface(chance.float().cpu().numpy())
    points, _ = trimesh.sample.sample_surface(mesh, count, seed=0)

    return torch.tensor(np.asarray(points), dtype=torch.float32, device=chance.device)


def overlap(predicted, correct):
    """Cells solid in both, as a share of the cells solid in either (IoU), for each object."""
    both = (predicted & correct).flatten(1).sum(1)
    either = (predicted | correct).flatten(1).sum(1)

    return both / either.clamp(min=1)


def colour_error(predicted, correct, coloured):
    """Average colour mistake, from 0 to 1, over the cells that have dots, for each object."""
    wrong = (predicted - correct).abs().mean(1) * coloured
    cells = coloured.flatten(1).sum(1)

    return wrong.flatten(1).sum(1) / cells.clamp(min=1)
