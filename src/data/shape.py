import math

import numpy as np
import torch

from src.data.stream import UnusableObject


def take_points(count=8192):
    """Pick random points on the object's surface.

    With 8,192, the typical gap between points is one pixel of our pictures.
    """
    import bpy

    posed = bpy.context.evaluated_depsgraph_get()
    triangles = []
    for part in bpy.context.scene.objects:
        if part.type != "MESH":
            continue
        part = part.evaluated_get(posed)
        mesh = part.data
        mesh.calc_loop_triangles()
        corners = np.empty(len(mesh.vertices) * 3, dtype=np.float32)
        mesh.vertices.foreach_get("co", corners)
        indices = np.empty(len(mesh.loop_triangles) * 3, dtype=np.int32)
        mesh.loop_triangles.foreach_get("vertices", indices)

        place = np.array(part.matrix_world)
        corners = corners.reshape(-1, 3) @ place[:3, :3].T + place[:3, 3]
        triangles.append(corners[indices].reshape(-1, 3, 3))

    a, b, c = torch.tensor(np.concatenate(triangles)).unbind(1)
    areas = torch.linalg.cross(b - a, c - a).norm(dim=1).cumsum(0)
    if not 0 < areas[-1] < math.inf:
        raise UnusableObject("no surface area")

    chosen = torch.searchsorted(areas, torch.rand(count, dtype=areas.dtype) * areas[-1], right=True)
    a, b, c = a[chosen], b[chosen], c[chosen]

    u, v = torch.rand(2, count, 1).double()
    u = u.sqrt()
    return ((1 - u) * a + u * (1 - v) * b + u * v * c).float()
