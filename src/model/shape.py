from itertools import pairwise

import timm
import torch
from torch import nn
from torch.nn import functional as F

from src.mesh import is_visible, towards_camera
from src.model.grid import (
    GRID_CELLS,
    cell_centres,
    to_grid,
    to_picture,
    to_world,
    usual_placement,
)
from src.training.score import colour_error, compare_shapes, mesh_points, overlap

PICTURE_READER = "vit_large_patch16_dinov3.lvd1689m"
PATCHES_PER_SIDE = 16
PATCHES = PATCHES_PER_SIDE**2

BLOCKS = 8**3
FEATURES = 16
NUMBERS_PER_HEAD = 64


class DinoReader(nn.Module):
    """DINOv3, a ready-made model that describes each patch of a picture."""

    width = 1024

    def __init__(self):
        super().__init__()
        self.vit = timm.create_model(PICTURE_READER, pretrained=True).requires_grad_(False)

        settings = self.vit.pretrained_cfg
        self.register_buffer("mean", torch.tensor(settings["mean"])[:, None, None])
        self.register_buffer("std", torch.tensor(settings["std"])[:, None, None])

    def train(self, mode=True):
        return super().train(False)

    @torch.no_grad()
    def forward(self, pictures):
        tokens = self.vit.forward_features((pictures - self.mean) / self.std)
        return tokens[:, self.vit.num_prefix_tokens :]


class ShapeModel(nn.Module):
    """Look at one picture and say which cells of a 64x64x64 grid are solid, and their colour.

    Each cell first looks up the pixel it would appear at. A 3D U-Net then works on the cells,
    with a transformer in its middle that also sees the whole picture.
    """

    def __init__(self, reader=None, width=768, depth=12, channels=24):
        super().__init__()
        self.settings = {"width": width, "depth": depth, "channels": channels}
        self.reader = reader or DinoReader()

        centres = cell_centres()
        self.register_buffer("centres", centres, persistent=False)
        self.register_buffer("spots", to_picture(centres, usual_placement()), persistent=False)

        self.shorten = nn.Linear(self.reader.width, FEATURES)

        sizes = [channels, 2 * channels, 4 * channels, 8 * channels]
        rgba, xyz = 4, 3
        self.down = nn.ModuleList([_block(rgba + FEATURES + xyz, channels)])
        self.down.extend(_block(before, after, stride=2) for before, after in pairwise(sizes))

        self.join = nn.Linear(self.reader.width, width)
        self.patch_places = nn.Parameter(torch.randn(PATCHES, width) * 0.02)
        self.enter = nn.Linear(sizes[-1], width)
        self.cells = nn.Parameter(torch.randn(BLOCKS, width) * 0.02)
        self.think = _transformer(width, depth)
        self.leave = nn.Linear(width, sizes[-1])

        steps = list(pairwise(sizes[::-1]))
        self.up = nn.ModuleList(nn.ConvTranspose3d(a, b, 2, stride=2) for a, b in steps)
        self.mix = nn.ModuleList(_block(b, b) for _, b in steps)

        solid, rgb = 1, 3
        self.answer = nn.Conv3d(channels, solid + rgb, 3, padding=1)

    def forward(self, images):
        """Take RGBA pictures [B,4,256,256].

        Gives solid logits [B,64,64,64] and colours [B,3,64,64,64].
        """
        colour, alpha = (images / 255).split([3, 1], dim=1)
        colour = colour * alpha
        on_grey = colour + 0.5 * (1 - alpha)
        patches = self.reader(on_grey)

        grid = self._look_up(torch.cat([colour, alpha], dim=1), patches)

        skips = []
        for shrink in self.down:
            grid = shrink(grid)
            skips.append(grid)

        grid = skips.pop()
        grid = grid + self._think_about(grid, patches)

        for grow, mix, skip in zip(self.up, self.mix, reversed(skips), strict=True):
            grid = mix(grow(grid) + skip)

        answer = self.answer(grid)
        return answer[:, 0], answer[:, 1:].sigmoid()

    def _look_up(self, pictures, patches):
        """For every cell, what the picture shows where the cell would appear."""
        count = len(pictures)
        features = self.shorten(patches).transpose(1, 2)
        features = features.reshape(count, -1, PATCHES_PER_SIDE, PATCHES_PER_SIDE).float()

        spots = self.spots[:, :, None].expand(count, -1, -1, -1)
        pixels = F.grid_sample(pictures, spots, align_corners=False)
        descriptions = F.grid_sample(features, spots, align_corners=False)
        where = self.centres.T[None, :, :, None].expand(count, -1, -1, -1)

        known = torch.cat([pixels, descriptions, where], dim=1)
        return known.reshape(count, -1, GRID_CELLS, GRID_CELLS, GRID_CELLS)

    def _think_about(self, grid, patches):
        blocks = self.enter(grid.flatten(2).transpose(1, 2)) + self.cells
        picture = self.join(patches) + self.patch_places

        tokens = self.think(torch.cat([blocks, picture], dim=1))
        return self.leave(tokens[:, :BLOCKS]).transpose(1, 2).reshape(grid.shape)

    def loss(self, batch):
        logits, colour = self(batch["images"])
        logits, solid = logits.float(), batch["solid"]

        wrong_cells = F.binary_cross_entropy_with_logits(logits, solid)
        wrong_shape = _dice_loss(logits.sigmoid(), solid)
        wrong_colour = colour_error(colour.float(), batch["colour"], batch["coloured"]).mean()

        return wrong_cells + wrong_shape + wrong_colour

    def score(self, batch):
        logits, colour = self(batch["images"])
        chance = logits.float().sigmoid()

        return compare_to_dots(chance, batch) | {
            "overlap": overlap(chance > 0.5, batch["solid"] > 0.5),
            "colour": colour_error(colour.float(), batch["colour"], batch["coloured"]),
        }


def _block(before, after, stride=1):
    return nn.Sequential(
        nn.Conv3d(before, after, 3, stride=stride, padding=1),
        nn.GroupNorm(8, after),
        nn.GELU(),
    )


def _transformer(width, depth):
    layer = nn.TransformerEncoderLayer(
        width,
        nhead=width // NUMBERS_PER_HEAD,
        dim_feedforward=4 * width,
        dropout=0,
        activation="gelu",
        batch_first=True,
        norm_first=True,
    )
    return nn.TransformerEncoder(
        layer,
        depth,
        norm=nn.LayerNorm(width),
        enable_nested_tensor=False,
    )


def _dice_loss(chance, solid):
    both = (chance * solid).flatten(1).sum(1)
    total = chance.flatten(1).sum(1) + solid.flatten(1).sum(1)

    return 1 - (2 * both / total.clamp(min=1)).mean()


def compare_to_dots(chance, batch):
    """Score each grid's surface against the correct dots, in the dots' units."""
    results = []
    for i, grid in enumerate(chance):
        placement = batch["placement"][i : i + 1].cpu()
        middle, longest = batch["middle"][i].cpu(), batch["longest"][i].cpu()
        dots = batch["dots"][i].cpu()

        surface_points = to_world(mesh_points(grid, len(dots)).cpu(), placement)[0]
        predicted = (surface_points - middle) / longest

        dots_on_grid = to_grid(dots * longest + middle, placement)[0].numpy()
        towards = towards_camera(dots_on_grid, placement)
        in_sight = is_visible(dots_on_grid, towards, batch["solid"][i].cpu().numpy())

        results.append(compare_shapes(predicted, dots, in_sight))

    return {name: torch.stack([result[name] for result in results]) for name in results[0]}


def trained_weights(model):
    weights = model.state_dict()
    return {name: weight for name, weight in weights.items() if not _is_reader(name)}


def load_weights(model, weights):
    missing, unexpected = model.load_state_dict(weights, strict=False)
    missing = [name for name in missing if not _is_reader(name)]

    if missing or unexpected:
        raise ValueError(f"wrong weights: missing {missing}, unexpected {unexpected}")


def load_model(path, device="cpu", reader=None):
    saved = torch.load(path, map_location=device, weights_only=True)

    model = ShapeModel(reader, **saved["settings"])
    load_weights(model, saved["weights"])

    return model.to(device).eval()


def _is_reader(name):
    return name.startswith("reader.")
