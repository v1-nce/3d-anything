import bpy
import pytest

from src.data.render import take_pictures
from src.data.stream import UnusableObject


def test_pictures(tmp_path):
    # A big red box, far from the centre
    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.ops.mesh.primitive_cube_add(location=(500, -300, 90), scale=(80, 20, 20))
    red = bpy.data.materials.new("red")
    red.node_tree.nodes["Principled BSDF"].inputs["Base Color"].default_value = (1, 0, 0, 1)
    bpy.context.object.data.materials.append(red)
    bpy.ops.export_scene.gltf(filepath=str(tmp_path / "box.glb"))

    sample = take_pictures(tmp_path / "box.glb", views=3, size=64)

    assert sample["images"].shape == (3, 4, 64, 64)
    assert sample["cameras"].shape == (3, 4, 4)
    for red, green, _, alpha in sample["images"].float():
        box = alpha == 255
        assert red[box].min() > 100  # no dark sides
        assert red[box].mean() > 2 * green[box].mean()  # still red
        assert alpha[[0, -1]].max() == alpha[:, [0, -1]].max() == 0  # not cut off


def test_broken_file(tmp_path):
    (tmp_path / "broken.glb").write_bytes(b"not a 3D file")
    with pytest.raises(UnusableObject):
        take_pictures(tmp_path / "broken.glb")
