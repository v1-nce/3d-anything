import io
import zlib

import numpy as np
import torch
from PIL import Image
from torch.nn import functional as F
from torch.utils.data import DataLoader

from src.data.batches import PreparedObjects, to_viewer
from src.data.cap3d import crop, turn_to_viewer
from src.model.grid import FINE_CELLS, cell_centres, placement_of, to_grid, to_picture, to_world

# A long bar with a post on top, towards one end and one side, so no flip or axis swap looks alike.
# Each box is its lower and upper corner, in the viewer's frame before any turning.
BOXES = [[(-0.5, -0.25, -0.125), (0.5, 0.0, 0.125)], [(0.25, 0.0, 0.0), (0.5, 0.25, 0.125)]]
CORNERS = [[a, b, c] for box in BOXES for a, _, _ in box for _, b, _ in box for _, _, c in box]
RED_AND_BLUE_IN_ONE_CELL = [[0.4, 0.2, 0.07], [0.401, 0.201, 0.071]]
DOTS = CORNERS + RED_AND_BLUE_IN_ONE_CELL

# The prepared object is smaller and off centre
SHRINK = 0.5
SHIFT = torch.tensor([0.125, 0.0, 0.0])


def fill(boxes, cells):
    centres = (np.arange(cells) + 0.5) / cells - 0.5
    x, y, z = np.meshgrid(centres, centres, centres, indexing="ij")
    solid = np.zeros((cells,) * 3, bool)
    for low, high in boxes:
        solid |= (
            (x > low[0])
            & (x < high[0])
            & (y > low[1])
            & (y < high[1])
            & (z > low[2])
            & (z < high[2])
        )

    return solid


def picture(shade):
    pixels = np.full((256, 256, 4), shade, np.uint8)
    data = io.BytesIO()
    Image.fromarray(pixels).save(data, "WEBP", lossless=True)

    return data.getvalue()


def prepared_object(turn, uid="box"):
    """The boxes, stored so that `dots @ turn` brings them back to the viewer's frame."""
    back = turn.T
    stored = [(torch.tensor(box) * SHRINK + SHIFT) @ back for box in BOXES]
    boxes = [(box.amin(0).tolist(), box.amax(0).tolist()) for box in stored]
    dots = (torch.tensor(DOTS) * SHRINK + SHIFT) @ back
    colours = torch.tensor([[0, 255, 0]] * len(CORNERS) + [[255, 0, 0], [0, 0, 255]])

    return {
        "uid": uid,
        "pictures": [picture(shade) for shade in range(12)],
        "turns": turn.expand(12, 3, 3).clone(),
        "solid": zlib.compress(np.packbits(fill(boxes, 128)).tobytes()),
        "dots": dots.half(),
        "colours": colours.to(torch.uint8),
    }


def load(tmp_path, objects):
    torch.save(objects, tmp_path / "part.pt")
    return PreparedObjects([tmp_path / "part.pt"])


def test_turned_box_lands_in_the_right_cells(tmp_path):
    turns = [
        torch.tensor([[0.0, 0, 1], [1, 0, 0], [0, 1, 0]]),
        torch.tensor([[0.0, 0, -1], [0, 1, 0], [1, 0, 0]]),
    ]
    data = load(tmp_path, [prepared_object(turn) for turn in turns])
    batch = to_viewer(next(iter(DataLoader(data, batch_size=13))))

    # Both objects face their pictures the same way, so they share one grid
    dots = torch.tensor(DOTS) * SHRINK + SHIFT
    placement = placement_of(dots[None])
    assert torch.allclose(batch["placement"][[0, 12]], placement.expand(2, 3))

    cells = to_world(cell_centres(), placement)[0]
    either_way = 1 / FINE_CELLS

    def in_boxes(grow):
        inside = torch.zeros(len(cells), dtype=torch.bool)
        for box in BOXES:
            low, high = torch.tensor(box) * SHRINK + SHIFT
            inside |= ((cells > low - grow) & (cells < high + grow)).all(1)
        return inside

    for solid in (batch["solid"][0], batch["solid"][12]):
        solid = solid.flatten() > 0
        assert solid[in_boxes(-either_way)].all()
        assert not solid[~in_boxes(either_way)].any()

    cells = ((to_grid(dots[None], placement)[0] + 0.5) * 64).long()
    assert ((cells >= 0) & (cells < 64)).all()

    coloured = torch.zeros(64, 64, 64, dtype=torch.bool)
    coloured[*cells.T] = True
    mixed = cells[-1]

    for i in (0, 12):
        assert torch.equal(batch["coloured"][i], coloured)
        assert torch.allclose(batch["colour"][i][:, *mixed], torch.tensor([0.5, 0, 0.5]))
        green_cells = batch["colour"][i][1].sum()
        assert green_cells == coloured.sum() - 1


def camera_picture(dots, colours, origin, axes):
    seen = (dots - origin) @ axes.T
    zoom = 256 / np.tan(0.6911112070083618 / 2)
    pixels = np.zeros((512, 512, 4), np.uint8)
    for (right, down, forward), colour in zip(seen, colours, strict=True):
        column = int(right / forward * zoom + 256)
        row = int(down / forward * zoom + 256)
        pixels[row - 2 : row + 3, column - 2 : column + 3] = [*colour, 255]

    return torch.from_numpy(np.array(crop(pixels))).permute(2, 0, 1)


def test_a_cell_looks_up_exactly_the_pixel_showing_it():
    # Corners of a lopsided shape, each with its own colour, seen from an awkward angle
    dots = np.array(
        [
            [-0.5, -0.2, -0.3],
            [0.5, -0.2, -0.1],
            [0.1, 0.3, 0.35],
            [-0.2, 0.1, 0.4],
            [0.3, -0.3, 0.25],
            [0.0, 0.25, -0.4],
        ],
        np.float32,
    )
    colours = [(255, 0, 0), (0, 255, 0), (0, 0, 255), (255, 255, 0), (0, 255, 255), (255, 0, 255)]

    towards = np.array([0.5, -0.7, 0.51], np.float32)
    towards /= np.linalg.norm(towards)
    right = np.cross(-towards, [0, 0, 1]).astype(np.float32)
    right /= np.linalg.norm(right)
    axes = np.stack([right, np.cross(-towards, right), -towards])
    picture = camera_picture(dots, colours, 2 * towards, axes)

    turned = torch.from_numpy(dots @ turn_to_viewer({"axes": axes}))[None]
    placement = placement_of(turned)
    spots = to_picture(to_grid(turned, placement)[0], placement)
    seen = F.grid_sample(picture[None] / 255, spots[:, :, None], align_corners=False)

    assert torch.allclose(seen[0, :3, :, 0].T, torch.tensor(colours) / 255, atol=0.2)


def test_each_picture_belongs_to_its_object(tmp_path):
    turn = torch.eye(3)
    second = prepared_object(turn, uid="second")
    second["pictures"] = [picture(100 + shade) for shade in range(12)]
    data = load(tmp_path, [prepared_object(turn), second])

    assert len(data) == 24
    assert data.uids == ["box", "second"]
    assert data[3]["images"][0, 0, 0] == 3
    assert data[15]["images"][0, 0, 0] == 103
