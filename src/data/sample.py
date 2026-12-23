import math
from pathlib import Path

import numpy as np

from src.data.render import take_pictures
from src.data.shape import take_points
from src.data.stream import UnusableObject


def make_sample(path):
    """Turn a 3D file into pictures (the question) and surface points (the answer)."""
    load_object(path)
    return {**take_pictures(Path(path).parent), "points": take_points()}


def load_object(path):
    """Open a 3D file, centre it and make its longest side 1."""
    import bpy
    from mathutils import Vector

    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.app.debug_value = 1
    scene = bpy.context.scene

    try:
        bpy.ops.import_scene.gltf(filepath=str(path), disable_bone_shape=True)
    except RuntimeError as error:
        raise UnusableObject(f"cannot open {path}") from error
    parts = list(scene.objects)

    bpy.context.view_layer.update()
    posed = bpy.context.evaluated_depsgraph_get()
    meshes = [part.evaluated_get(posed) for part in parts if part.type == "MESH"]
    corners = [m.matrix_world @ Vector(c) for m in meshes if m.data.polygons for c in m.bound_box]
    if not corners:
        raise UnusableObject(f"no surface in {path}")
    low, high = np.min(corners, axis=0), np.max(corners, axis=0)
    longest = max(high - low)
    if not 0 < longest < math.inf:
        raise UnusableObject(f"no real size in {path}")

    parent = bpy.data.objects.new("parent", None)
    scene.collection.objects.link(parent)
    for part in parts:
        part.hide_render = part.type == "LIGHT"
        if not part.parent:
            part.parent = parent
    parent.scale = [1 / longest] * 3
    parent.location = -(low + high) / 2 / longest
    bpy.context.view_layer.update()
