import math
import os
import random
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import get_worker_info


def take_pictures(folder, views=4, size=256):
    """Take pictures of the object from random angles, mostly from the side or above."""
    import bpy
    from mathutils import Matrix, Vector

    scene = bpy.context.scene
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

    picture = str(Path(folder) / "picture.png")
    images, cameras = [], []
    for view in range(views):
        direction = Vector([random.gauss() for _ in range(3)]).normalized()
        if view > 0:  # from below, many objects only show their base
            direction.z = abs(direction.z)
        rotation = direction.to_track_quat("Z", "Y")
        camera.matrix_world = Matrix.LocRotScale(direction * distance, rotation, None)
        bpy.ops.render.render()
        bpy.data.images["Render Result"].save_render(picture)
        images.append(np.array(Image.open(picture).convert("RGBA")))
        cameras.append(np.array(camera.matrix_world, dtype=np.float32))

    return {
        "images": torch.tensor(np.stack(images)).permute(0, 3, 1, 2),
        "cameras": torch.tensor(np.stack(cameras)),
    }
