import numpy as np
import pytest
import torch
import trimesh
from PIL import Image

from src.mesh import fit_outline, make_mesh, save_glb
from src.model.grid import cell_centres, lines_of_sight, to_picture, usual_placement

LINE = (np.arange(64) + 0.5) / 64 - 0.5
X, Y, Z = np.meshgrid(LINE, LINE, LINE, indexing="ij")
RED, GREEN, BLUE = (1, 0, 0), (0, 1, 0), (0, 0, 1)


def box(x, y, z):
    inside = [(low < c) & (c < high) for c, (low, high) in zip((X, Y, Z), (x, y, z), strict=True)]
    return np.logical_and.reduce(inside).astype(np.float32)


def paint(colour, where=None, other=(0, 0, 0)):
    where = np.ones_like(X, bool) if where is None else where
    return np.where(
        where, np.array(colour)[:, None, None, None], np.array(other)[:, None, None, None]
    )


def picture(left=RED, right=None):
    pixels = np.zeros((256, 256, 4), np.uint8)
    pixels[13:243, 13:128] = [*np.multiply(left, 255), 255]
    pixels[13:243, 128:243] = [*np.multiply(right or left, 255), 255]

    return Image.fromarray(pixels)


def saved(tmp_path, chance, colour, photo):
    save_glb(make_mesh(chance, colour, photo), tmp_path / "object.glb")
    (mesh,) = trimesh.load_scene(tmp_path / "object.glb").geometry.values()

    linear = mesh.visual.vertex_attributes["color"][:, :3] / 255
    dark = linear * 12.92
    bright = 1.055 * linear ** (1 / 2.4) - 0.055
    srgb = np.where(linear <= 0.0031308, dark, bright)

    return mesh, srgb


def near(colours, colour):
    assert len(colours)
    assert np.abs(colours - colour).mean() < 0.05


@pytest.mark.parametrize(
    "chance, size",
    [
        ((np.sqrt(X**2 + Y**2 + Z**2) < 0.4).astype(np.float32), [0.8, 0.8, 0.8]),
        (box((-0.5, 0.5), (-0.25, 0.25), (-0.125, 0.125)), [1, 0.5, 0.25]),
    ],
    ids=["sphere", "box reaching the edge"],
)
def test_closed_with_faces_outward(tmp_path, chance, size):
    mesh, _ = saved(tmp_path, chance, paint(BLUE), picture())

    assert mesh.is_watertight
    assert mesh.volume > 0
    assert mesh.extents == pytest.approx(size, abs=0.03)


def test_left_right_up_and_front_stay_where_they_are(tmp_path):
    bar = box((-0.4, 0.4), (-0.4, -0.2), (-0.1, 0.1))
    tower_on_the_right = box((0.2, 0.4), (-0.4, 0.4), (-0.1, 0.1))
    nose_on_the_left = box((-0.4, -0.2), (-0.4, -0.2), (-0.1, 0.4))
    chance = np.maximum.reduce([bar, tower_on_the_right, nose_on_the_left])
    colour = paint(RED, (X > 0.15) & (Y > -0.1), other=BLUE)
    colour = np.where((Z > 0.15), paint(GREEN), colour)
    see_through = Image.new("RGBA", (256, 256))
    see_through.putpixel((0, 0), (0, 0, 0, 255))
    see_through.putpixel((255, 255), (0, 0, 0, 255))
    mesh, colours = saved(tmp_path, chance, colour, see_through)
    x, y, z = mesh.vertices.T

    assert x[y > 0.1].min() > 0.15
    assert x[z > 0.2].max() < -0.15
    near(colours[y > 0.2], RED)
    near(colours[z > 0.25], GREEN)
    near(colours[(x < 0) & (z < 0)], BLUE)


def test_front_takes_the_photo_and_back_keeps_the_prediction(tmp_path):
    chance = box((-0.3, 0.3), (-0.3, 0.3), (-0.2, 0.2))
    mesh, colours = saved(tmp_path, chance, paint(BLUE), picture(left=RED, right=GREEN))
    x, _, z = mesh.vertices.T
    away_from_rounded_edges = (np.abs(mesh.vertices[:, :2]) < 0.27).all(1)
    front = away_from_rounded_edges & (z > 0.19)
    back = z < -0.19

    near(colours[front & (x < -0.1)], RED)
    near(colours[front & (x > 0.1)], GREEN)
    near(colours[back], BLUE)
    near(colours[(np.abs(x) > 0.29) & (np.abs(z) < 0.1)], BLUE)


def test_photo_does_not_reach_hidden_surfaces(tmp_path):
    back = box((-0.4, 0.4), (-0.4, 0.4), (-0.3, -0.2))
    stem = box((-0.05, 0.05), (-0.05, 0.05), (-0.3, 0.3))
    front = box((-0.2, 0.2), (-0.2, 0.2), (0.2, 0.3))
    chance = np.maximum.reduce([back, stem, front])
    mesh, colours = saved(tmp_path, chance, paint(BLUE), picture(left=RED))
    x, y, z = mesh.vertices.T
    behind_front = (np.abs(z + 0.2) < 0.01) & (np.abs(x - 0.12) < 0.04) & (np.abs(y) < 0.1)
    beside_front = (np.abs(z + 0.2) < 0.01) & (x > 0.3) & (x < 0.37) & (np.abs(y) < 0.37)
    on_front = (z > 0.29) & (np.abs(x) < 0.17) & (np.abs(y) < 0.17)

    near(colours[behind_front], BLUE)
    near(colours[beside_front], RED)
    near(colours[on_front], RED)


def test_colour_comes_from_the_surface_cells(tmp_path):
    chance = box((-0.3, 0.3), (-0.3, 0.3), (-0.3, 0.3))
    surface_cells = (chance > 0) & (np.maximum.reduce([np.abs(X), np.abs(Y), np.abs(Z)]) > 0.28)
    _, colours = saved(tmp_path, chance, paint(GREEN, surface_cells, other=RED), picture(GREEN))

    near(colours, GREEN)


def test_specks_are_dropped_but_small_parts_stay(tmp_path):
    body = box((-0.2, 0.2), (-0.2, 0.2), (-0.2, 0.2))
    part = box((0.3, 0.4), (-0.05, 0.05), (-0.05, 0.05))
    speck = box((-0.47, -0.44), (-0.03, 0), (-0.03, 0))
    mesh, _ = saved(tmp_path, np.maximum.reduce([body, part, speck]), paint(BLUE), picture())

    assert mesh.bounds[:, 0] == pytest.approx([-0.2, 0.4], abs=0.03)


def test_nothing_solid(tmp_path):
    with pytest.raises(ValueError, match="nothing solid"):
        make_mesh(np.zeros((64, 64, 64)), paint(BLUE), picture())


def test_photo_colours_land_where_the_camera_sees_them(tmp_path):
    chance = box((-0.3, 0.3), (-0.3, 0.3), (0.0, 0.3))
    spot = torch.tensor([[0.15, -0.1, 0.3]])
    column, row = ((to_picture(spot, usual_placement())[0, 0] + 1) * 128).round().int().tolist()
    pixels = np.array(picture(RED))
    pixels[row - 4 : row + 5, column - 4 : column + 5] = [0, 255, 0, 255]
    mesh, colours = saved(tmp_path, chance, paint(BLUE), Image.fromarray(pixels))
    away = np.linalg.norm(mesh.vertices - spot.numpy(), axis=1)

    near(colours[away < 0.008], GREEN)

    x, y, z = mesh.vertices.T

    near(colours[(away > 0.08) & (z > 0.29) & (x < 0) & (x > -0.27) & (np.abs(y) < 0.27)], RED)


def test_line_of_sight_is_seen_at_its_own_pixel():
    placement = torch.tensor([[0.2, -0.1, 1.2]])
    lines = lines_of_sight(8, 5, placement)

    assert lines[..., 2].abs().max() < 0.5

    line = (torch.arange(8) + 0.5) / 4 - 1
    for depth in lines:
        right, down = to_picture(depth.reshape(-1, 3), placement)[0].reshape(8, 8, 2).unbind(-1)
        assert torch.allclose(right, line.expand(8, 8), atol=1e-5)
        assert torch.allclose(down, line[:, None].expand(8, 8), atol=1e-5)


def test_outline_brings_back_unsure_parts_and_cuts_what_sticks_out():
    sure = box((-0.3, 0.0), (-0.3, 0.3), (-0.2, 0.2))
    unsure = 0.2 * box((0.0, 0.3), (-0.05, 0.05), (-0.1, 0.1))
    outside = box((-0.2, -0.1), (-0.48, -0.3), (-0.2, 0.2))
    spots = to_picture(cell_centres(), usual_placement())[0]
    seen = torch.from_numpy(np.maximum(sure, unsure) > 0).flatten()
    column, row = ((spots[seen] + 1) * 128).long().clamp(0, 255).T.numpy()
    pixels = np.zeros((256, 256, 4), np.uint8)
    pixels[row.min() : row.max() + 1, column.min() : column.max() + 1, 3] = 255

    fitted = fit_outline(np.maximum.reduce([sure, unsure, outside]), pixels)

    assert (fitted[box((0.0, 0.25), (-0.04, 0.04), (-0.08, 0.08)) > 0] > 0.5).all()
    assert (fitted[box((-0.25, -0.05), (-0.25, 0.25), (-0.15, 0.15)) > 0] > 0.5).all()
    assert (fitted[box((-0.5, 0.5), (-0.5, -0.4), (-0.5, 0.5)) > 0] < 0.5).all()
