import numpy as np
import torch
import trimesh

from src.mesh import surface


def chamfer_distance(predicted, correct):
    """Average gap between two shapes made of dots, where 0.01 is 1% of the object's length.

    Every dot is matched to the nearest dot in the other shape, in both directions.
    """
    pairs = zip(predicted, correct, strict=True)
    return torch.stack([_gap(*pair) for pair in pairs])


def _gap(predicted, correct):
    with torch.no_grad(), torch.autocast(predicted.device.type, enabled=False):
        distances = torch.cdist(predicted, correct)
        nearest_correct = distances.argmin(dim=1)
        nearest_predicted = distances.argmin(dim=0)

    extra = (predicted - correct[nearest_correct]).norm(dim=1).mean()
    missing = (predicted[nearest_predicted] - correct).norm(dim=1).mean()

    return (extra + missing) / 2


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
