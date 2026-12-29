import io
import zlib

import numpy as np
import torch
from PIL import Image
from torch.nn import functional as F
from torch.utils.data import Dataset

from src.model.grid import (
    FINE_CELLS,
    GRID_CELLS,
    cell_centres,
    placement_of,
    to_grid,
    to_world,
)

SOLID_SHARE = 0.3  # of a cell; at 0.5, thin walls got holes in 8% of validation objects


class PreparedObjects(Dataset):
    """Every picture of every prepared object, kept compressed in memory until it is asked for."""

    def __init__(self, files):
        self.parts = [_pack(torch.load(file, weights_only=True)) for file in files]
        self.places = [(part, i) for part in self.parts for i in range(len(part["uid"]))]
        self.uids = [part["uid"][i] for part, i in self.places]
        self.views = self.parts[0]["turns"].shape[1]

    def __len__(self):
        return len(self.places) * self.views

    def __getitem__(self, index):
        number, view = divmod(index, self.views)
        part, i = self.places[number]

        return {
            "images": _read_picture(part["pictures"][i * self.views + view]),
            "solid": _read_solid(part["solid"][i]),
            "dots": part["dots"][i],
            "colours": part["colours"][i],
            "turn": part["turns"][i, view],
        }


class _Packed:
    """Many byte strings in one array, so loader workers share the memory and never copy it."""

    def __init__(self, strings):
        self.data = np.frombuffer(b"".join(strings), np.uint8)
        self.ends = np.cumsum([0] + [len(string) for string in strings])

    def __getitem__(self, i):
        return self.data[self.ends[i] : self.ends[i + 1]].tobytes()


def _pack(objects):
    pictures = [picture for item in objects for picture in item["pictures"]]

    return {
        "uid": [item["uid"] for item in objects],
        "pictures": _Packed(pictures),
        "solid": _Packed([item["solid"] for item in objects]),
        "turns": torch.stack([item["turns"] for item in objects]),
        "dots": torch.stack([item["dots"] for item in objects]),
        "colours": torch.stack([item["colours"] for item in objects]),
    }


def _read_picture(data):
    picture = Image.open(io.BytesIO(data)).convert("RGBA")
    return torch.from_numpy(np.array(picture)).permute(2, 0, 1)


def _read_solid(data):
    bits = np.frombuffer(zlib.decompress(data), np.uint8)
    cells = np.unpackbits(bits).reshape(FINE_CELLS, FINE_CELLS, FINE_CELLS)

    return torch.from_numpy(cells)


@torch.no_grad()
def to_viewer(batch):
    """Turn a batch to face its pictures, and give its answers in each picture's grid.

    The viewer's frame has x to the right, y up and z towards the viewer. "solid" and "colour" are
    in the grid that fits the picture. "dots" are centred and have a longest side of 1, which is
    the unit all scores use; "middle" and "longest" say how to get there from the turned frame.
    """
    turn = batch["turn"].float()
    dots = batch["dots"].float() @ turn
    placement = placement_of(dots)

    low, high = dots.amin(1, keepdim=True), dots.amax(1, keepdim=True)
    middle = (low + high) / 2
    longest = (high - low).amax(2, keepdim=True)

    colour, coloured = _cell_colours(to_grid(dots, placement), batch["colours"].float() / 255)

    return {
        "images": batch["images"],
        "placement": placement,
        "dots": (dots - middle) / longest,
        "middle": middle,
        "longest": longest,
        "solid": _turned_solid(batch["solid"], turn, placement),
        "colour": colour,
        "coloured": coloured,
    }


def _turned_solid(solid, turn, placement):
    places = to_world(cell_centres(turn.device), placement) @ turn.transpose(1, 2)

    # grid_sample wants (z, y, x) for a volume stored as [x, y, z], on a scale from -1 to 1
    spots = (2 * places).flip(-1).reshape(len(turn), GRID_CELLS, GRID_CELLS, GRID_CELLS, 3)
    fullness = F.grid_sample(solid[:, None].float(), spots, align_corners=False)[:, 0]

    return (fullness >= SOLID_SHARE).float()


def _cell_colours(dots, colours):
    """Mean colour of the dots in each cell, and which cells have any dots."""
    batch = len(dots)
    cells = GRID_CELLS**3

    x, y, z = ((dots + 0.5) * GRID_CELLS).long().clamp(0, GRID_CELLS - 1).unbind(-1)
    first_cell = torch.arange(batch, device=dots.device)[:, None] * cells
    cell_of_dot = (first_cell + (x * GRID_CELLS + y) * GRID_CELLS + z).flatten()

    inside = (dots.abs() < 0.5).all(-1, keepdim=True).float()
    colour_and_count = torch.cat([colours * inside, inside], -1).flatten(0, 1)

    total = torch.zeros(batch * cells, 4, device=dots.device)
    total.index_add_(0, cell_of_dot, colour_and_count)
    colour, count = total[:, :3], total[:, 3:]
    colour = colour / count.clamp(min=1)

    shape = (batch, GRID_CELLS, GRID_CELLS, GRID_CELLS)
    return colour.reshape(*shape, 3).permute(0, 4, 1, 2, 3), count.reshape(shape) > 0
