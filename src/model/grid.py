"""The grid of cells the model answers in, and where each cell appears in the picture."""

import math

import torch
from torch.nn import functional as F

GRID_CELLS = 64
FINE_CELLS = 128
OBJECT_SHARE = 0.9
CAMERA_DISTANCE = 2.0
HALF_VIEW = math.tan(0.6911112070083618 / 2)
GRID_MARGIN = 1.2
USUAL_SIZE = 1.399


def placement_of(dots):
    """Where the silhouette of turned dots [B,N,3] is in the camera's full picture.

    Gives the middle of its box (x right, y up) and its longest side, where the picture runs from
    -1 to 1.
    """
    flat = _project(dots)
    low, high = flat.amin(1), flat.amax(1)

    middle = (low + high) / 2
    longest = (high - low).amax(1, keepdim=True)

    return torch.cat([middle, longest], dim=1)


def usual_placement(device="cpu"):
    return torch.tensor([[0.0, 0.0, USUAL_SIZE]], device=device)


def cell_centres(device="cpu"):
    """The middle of every cell, on the grid's own scale of -0.5 to 0.5."""
    line = (torch.arange(GRID_CELLS, device=device) + 0.5) / GRID_CELLS - 0.5
    return torch.cartesian_prod(line, line, line)


def to_world(places, placement):
    """Take places on the grid's scale [N,3] to the turned frame of each picture, [B,N,3]."""
    centre, side = _grid_box(placement)
    return centre + places * side


def to_grid(places, placement):
    """Take places in the turned frame to the grid's scale, the opposite of to_world."""
    centre, side = _grid_box(placement)
    return (places - centre) / side


def to_picture(places, placement):
    """Where places on the grid's scale [N,3] appear in each cut out picture, [B,N,2].

    The answer is what grid_sample reads: x to the right and y down, from -1 to 1.
    """
    flat = _project(to_world(places, placement))

    middle = placement[:, None, :2]
    size = placement[:, None, 2:]
    spot = (flat - middle) / size * 2 * OBJECT_SHARE

    return spot * spot.new_tensor([1, -1])


def lines_of_sight(pixels, steps, placement):
    """Places on the grid's scale along the line behind each pixel, [steps,pixels,pixels,3].

    The opposite of to_picture, for one picture of pixels x pixels, from the grid's front to back.
    """
    line = (torch.arange(pixels) + 0.5) / pixels * 2 - 1
    down, right = torch.meshgrid(line, line, indexing="ij")

    middle, size = placement[0, :2], placement[0, 2]
    flat = torch.stack([right, -down], -1) * size / (2 * OBJECT_SHARE) + middle

    _, side = _grid_box(placement)
    away = CAMERA_DISTANCE + side.item() * ((torch.arange(steps) + 0.5) / steps - 0.5)
    away = away[:, None, None, None].expand(-1, pixels, pixels, 1)

    world = torch.cat([flat * HALF_VIEW * away, CAMERA_DISTANCE - away], -1)
    return to_grid(world, placement)


def _project(places):
    return places[..., :2] / (CAMERA_DISTANCE - places[..., 2:]) / HALF_VIEW


def _grid_box(placement):
    """Centre and side of each grid in the turned frame: around the silhouette, at z = 0."""
    centre = F.pad(placement[:, :2] * CAMERA_DISTANCE * HALF_VIEW, (0, 1))
    side = placement[:, 2:] * CAMERA_DISTANCE * HALF_VIEW * GRID_MARGIN

    return centre[:, None], side[:, None]
