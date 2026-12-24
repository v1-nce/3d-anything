import json
import struct

import bpy
import pytest
import torch

from src.data.sample import MAX_PARTS, make_sample
from src.data.stream import UnusableObject


@pytest.fixture(scope="module")
def sample(tmp_path_factory):
    path = tmp_path_factory.mktemp("box") / "box.glb"
    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.ops.mesh.primitive_cube_add(location=(500, -300, 90), scale=(80, 20, 20))
    red = bpy.data.materials.new("red")
    red.node_tree.nodes["Principled BSDF"].inputs["Base Color"].default_value = (1, 0, 0, 1)
    bpy.context.object.data.materials.append(red)
    bpy.ops.export_scene.gltf(filepath=str(path))
    return make_sample(path)


def test_pictures(sample):
    assert sample["images"].shape == (4, 4, 256, 256)
    assert sample["cameras"].shape == (4, 4, 4)
    for red, green, _, alpha in sample["images"].float():
        box = alpha == 255
        assert red[box].min() > 100
        assert red[box].mean() > 2 * green[box].mean()
        assert alpha[[0, -1]].max() == alpha[:, [0, -1]].max() == 0  # the object is not cut off


def test_most_pictures_are_from_the_side_or_above(sample):
    heights = sample["cameras"][:, 2, 3]
    assert (heights[1:] >= 0).all()


def test_points_cover_the_surface_evenly(sample):
    points = sample["points"]
    assert points.shape == (8192, 3)
    sides = (points.abs() - torch.tensor([0.5, 0.125, 0.125])).abs() < 1e-4
    assert sides.any(dim=1).all()
    ends = sides[:, 0].float().mean()
    assert 0.07 < ends < 0.16  # the two ends are 1/9 of the surface


def test_points_line_up_with_the_pictures(sample):
    points = torch.cat([sample["points"], torch.ones(8192, 1)], dim=1)
    for image, camera in zip(sample["images"], sample["cameras"], strict=True):
        x, y, z, _ = (points @ camera.inverse().T).unbind(1)
        zoom = 128 / torch.tan(torch.deg2rad(torch.tensor(20.0)))
        column = (128 + zoom * x / -z).long()
        row = (128 - zoom * y / -z).long()
        assert (image[3, row, column] > 0).float().mean() > 0.98


def test_too_many_parts(tmp_path):
    parts = json.dumps({"nodes": [{}] * (MAX_PARTS + 1)}).encode()
    header = struct.pack("<4sIII4s", b"glTF", 2, 20 + len(parts), len(parts), b"JSON")
    (tmp_path / "huge.glb").write_bytes(header + parts)
    with pytest.raises(UnusableObject, match="too many parts"):
        make_sample(tmp_path / "huge.glb")


def test_broken_file(tmp_path):
    (tmp_path / "broken.glb").write_bytes(b"not a 3D file")
    with pytest.raises(UnusableObject):
        make_sample(tmp_path / "broken.glb")
