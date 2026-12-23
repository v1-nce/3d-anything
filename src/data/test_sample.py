import bpy
import pytest
import torch

from src.data.sample import make_sample
from src.data.stream import UnusableObject


@pytest.fixture(scope="module")
def sample(tmp_path_factory):
    # A big red box, 160 x 40 x 40, far from the centre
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
        assert red[box].min() > 100  # no dark sides
        assert red[box].mean() > 2 * green[box].mean()  # still red
        assert alpha[[0, -1]].max() == alpha[:, [0, -1]].max() == 0  # not cut off


def test_points_cover_the_surface_evenly(sample):
    points = sample["points"]
    assert points.shape == (2048, 3)
    sides = (points.abs() - torch.tensor([0.5, 0.125, 0.125])).abs() < 1e-4
    assert sides.any(dim=1).all()  # every point is on a side of the box
    ends = sides[:, 0].float().mean()
    assert 0.07 < ends < 0.16  # the two small ends are 1/9 of the surface


def test_points_line_up_with_the_pictures(sample):
    points = torch.cat([sample["points"], torch.ones(2048, 1)], dim=1)
    for image, camera in zip(sample["images"], sample["cameras"], strict=True):
        x, y, z, _ = (points @ camera.inverse().T).unbind(1)
        zoom = 128 / torch.tan(torch.deg2rad(torch.tensor(20.0)))
        column = (128 + zoom * x / -z).long()
        row = (128 - zoom * y / -z).long()
        assert (image[3, row, column] > 0).float().mean() > 0.98


def test_broken_file(tmp_path):
    (tmp_path / "broken.glb").write_bytes(b"not a 3D file")
    with pytest.raises(UnusableObject):
        make_sample(tmp_path / "broken.glb")
