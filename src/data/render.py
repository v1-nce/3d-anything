import math
import os
import random

import numpy as np
import torch
from PIL import Image
from torch.utils.data import get_worker_info

from src.data.stream import UnusableObject


def take_pictures(path, views=4, size=256):
    """Photograph a 3D file from random directions."""
    import bpy
    from mathutils import Matrix, Vector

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

    scene.world = bpy.data.worlds.new("world")
    glow = scene.world.node_tree.nodes["Background"].inputs
    glow["Color"].default_value = (1, 1, 1, 1)
    glow["Strength"].default_value = 0.5
    sun = bpy.data.objects.new("sun", bpy.data.lights.new("sun", "SUN"))
    sun.data.energy = math.pi / 2
    sun.rotation_euler = (math.radians(40), 0, math.radians(30))
    scene.collection.objects.link(sun)

    camera = bpy.data.objects.new("camera", bpy.data.cameras.new("camera"))
    camera.data.angle = math.radians(40)
    distance = math.sqrt(3) / 2 / math.sin(camera.data.angle / 2)
    scene.collection.objects.link(camera)
    scene.camera = camera

    worker = get_worker_info()
    scene.render.engine = "CYCLES"
    scene.cycles.samples = 32
    scene.render.resolution_x = scene.render.resolution_y = size
    scene.render.film_transparent = True
    scene.render.image_settings.color_mode = "RGBA"
    scene.view_settings.view_transform = "Standard"
    scene.render.threads_mode = "FIXED"
    scene.render.threads = max(1, os.process_cpu_count() // (worker.num_workers if worker else 1))

    images, cameras = [], []
    for _ in range(views):
        direction = Vector([random.gauss() for _ in range(3)]).normalized()
        rotation = direction.to_track_quat("Z", "Y")
        camera.matrix_world = Matrix.LocRotScale(direction * distance, rotation, None)
        bpy.ops.render.render()
        bpy.data.images["Render Result"].save_render(f"{path}.png")
        images.append(np.array(Image.open(f"{path}.png").convert("RGBA")))
        cameras.append(np.array(camera.matrix_world, dtype=np.float32))

    return {
        "images": torch.tensor(np.stack(images)).permute(0, 3, 1, 2),
        "cameras": torch.tensor(np.stack(cameras)),
    }
