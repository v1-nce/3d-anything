import json
import math
import struct
from pathlib import Path

import numpy as np

from src.data.render import take_pictures
from src.data.shape import take_points
from src.data.stream import UnusableObject

MAX_PARTS = 2000  # Blender opens 2,000 parts in 5 seconds, but 4,000 takes 35


def make_sample(path):
    """Turn a 3D file into pictures of the object and points on its surface."""
    if count_parts(path) > MAX_PARTS:
        raise UnusableObject(f"too many parts in {path}")
    load_object(path)
    return {**take_pictures(Path(path).parent), "points": take_points()}


def count_parts(path):
    """Count the parts in a 3D file without opening it in Blender, which can take minutes."""
    try:
        with open(path, "rb") as file:
            file.seek(12)
            length = struct.unpack("<I", file.read(4))[0]
            file.seek(20)
            return len(json.loads(file.read(length)).get("nodes", []))
    except (struct.error, ValueError) as error:
        raise UnusableObject(f"cannot read {path}") from error


def load_object(path):
    """Open a 3D file, move it to the centre and resize it so its longest side is 1."""
    import bpy
    from mathutils import Vector

    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.app.debug_value = 1  # hide Blender's progress messages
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
