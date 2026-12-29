import numpy as np
import torch
import trimesh
from scipy import ndimage
from skimage.measure import marching_cubes
from trimesh.visual import TextureVisuals
from trimesh.visual.material import PBRMaterial

from src.model.grid import (
    CAMERA_DISTANCE,
    FINE_CELLS,
    cell_centres,
    lines_of_sight,
    to_grid,
    to_picture,
    usual_placement,
)

SPECK_SHARE = 0.01
SMOOTH_IN = 0.5
SMOOTH_OUT = 0.52
SPLITS = 2
CELLS_PAST_SURFACE = 1.5


def make_mesh(chance, colour, picture):
    chance = drop_specks(chance)
    mesh = smooth(surface(chance))

    colours = cell_colours(mesh.vertices, chance, colour)
    colours = add_photo(colours, mesh, chance, picture)

    opaque = np.ones((len(colours), 1))
    stored = np.hstack([to_linear(colours), opaque])

    matte = PBRMaterial(metallicFactor=0.0, roughnessFactor=1.0)
    mesh.visual = TextureVisuals(material=matte)
    mesh.visual.vertex_attributes["color"] = (stored * 255).round().astype(np.uint8)

    return mesh


def save_glb(mesh, path):
    mesh.export(path, file_type="glb", include_normals=True)


def fit_outline(chance, picture):
    """Make the solid cells fill the object's outline in the picture, and stay inside it.

    A thin part goes missing when the model is unsure how deep it is, as no cell behind its pixel
    reaches one half. Dividing by the highest chance behind each pixel keeps the likeliest cells.
    """
    placement = usual_placement()
    alpha = np.asarray(picture, np.float32)[..., 3] / 255

    lines = lines_of_sight(len(chance), FINE_CELLS, placement).numpy()
    highest_behind_pixel = sample(chance, lines).max(0)

    column_row = to_picture(cell_centres(), placement)[0].numpy()
    spots = column_row[:, ::-1] / 2

    smallest = np.finfo(np.float32).eps
    highest = sample(highest_behind_pixel, spots).clip(smallest)
    fitted = chance.ravel() / highest * sample(alpha, spots)

    return fitted.clip(max=1).reshape(chance.shape)


def drop_specks(chance):
    touching = np.ones((3, 3, 3))
    labels, count = ndimage.label(chance > 0.5, structure=touching)
    if count == 0:
        raise ValueError("the model found nothing solid in this picture")

    sizes = np.bincount(labels.ravel())
    sizes[0] = 0
    is_speck = sizes < SPECK_SHARE * sizes.max()
    is_speck[0] = False

    return np.where(is_speck[labels], 0, chance)


def surface(chance):
    closed = np.pad(chance, 1)
    vertices, faces, _, _ = marching_cubes(closed, 0.5, gradient_direction="ascent")

    return trimesh.Trimesh((vertices - 0.5) / len(chance) - 0.5, faces)


def smooth(mesh):
    trimesh.smoothing.filter_taubin(mesh, lamb=SMOOTH_IN, nu=SMOOTH_OUT)

    for _ in range(SPLITS):
        mesh = mesh.subdivide()

    return mesh


def sample(grid, places, outside="constant"):
    """Read a grid at places from -0.5 to 0.5, blending between neighbouring cells."""
    index = (places + 0.5) * len(grid) - 0.5
    return ndimage.map_coordinates(grid, np.moveaxis(index, -1, 0), order=1, mode=outside)


def cell_colours(places, chance, colour):
    solid = chance > 0.5
    shell = solid & ~ndimage.binary_erosion(solid)

    nearest = ndimage.distance_transform_edt(~shell, return_distances=False, return_indices=True)
    filled = colour[:, *nearest]

    return np.stack([sample(channel, places, "nearest") for channel in filled], axis=1)


def add_photo(colours, mesh, chance, picture):
    """Use the photo's colours where the camera sees the surface, fading as it turns away."""
    vertices = np.asarray(mesh.vertices, np.float32)
    towards = towards_camera(vertices, usual_placement())

    facing = (mesh.vertex_normals * towards).sum(1).clip(0, 1)
    weight = facing * is_visible(vertices, towards, chance)

    photo = np.asarray(picture, np.float32) / 255
    alpha = photo[..., 3]
    row_column = pixels_of(vertices, alpha.shape)

    def look(channel):
        return ndimage.map_coordinates(channel, row_column, order=1)

    seen = np.stack([look(photo[..., c] * alpha) for c in range(3)], axis=1)
    own_weight = 1 - weight * look(alpha)

    return colours * own_weight[:, None] + seen * weight[:, None]


def towards_camera(vertices, placement):
    camera = to_grid(torch.tensor([0.0, 0.0, CAMERA_DISTANCE]), placement)[0, 0].numpy()

    towards = camera - vertices
    towards /= np.linalg.norm(towards, axis=1, keepdims=True)

    return towards


def is_visible(vertices, towards, chance):
    cells = len(chance)
    steps = (np.arange(cells, dtype=np.float32) + CELLS_PAST_SURFACE)[:, None] / cells
    ahead = vertices[:, None] + steps * towards[:, None]

    return sample(chance, ahead).max(axis=1) <= 0.5


def pixels_of(vertices, shape):
    spots = to_picture(torch.from_numpy(vertices), usual_placement())[0].numpy()
    column, row = ((spots + 1) / 2 * shape[::-1] - 0.5).T

    return [row, column]


def to_linear(colours):
    """Undo the screen's sRGB curve, as glTF stores vertex colours in linear light."""
    colours = colours.clip(0, 1)

    dark = colours / 12.92
    bright = ((colours + 0.055) / 1.055) ** 2.4

    return np.where(colours <= 0.04045, dark, bright)
