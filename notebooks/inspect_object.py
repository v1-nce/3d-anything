import json
import struct
from pathlib import Path

import torch

from src.data.sample import make_sample
from src.data.shape import take_points
from src.data.stream import UnusableObject

DOT_COUNTS = [512, 1024, 2048, 4096, 8192, 16384]
MAX_PARTS = 2000  # Blender opens 2,000 parts in 5 seconds, but 4,000 takes 35


def inspect_object(path):
    """Measure one 3D file for the EDA notebook."""
    facts = {"id": Path(path).stem, "parts": count_parts(path), "problem": ""}
    if facts["parts"] > MAX_PARTS:
        return {**facts, "problem": "too many parts"}
    try:
        images = make_sample(path)["images"]
    except UnusableObject:
        return {**facts, "problem": "cannot open"}

    dots, places = take_points(max(DOT_COUNTS)), take_points(2000)
    gaps = [torch.cdist(places, dots[:n]).min(dim=1).values.mean().item() for n in DOT_COUNTS]
    return {
        **facts,
        "picture": images[0, :, ::2, ::2].clone(),
        "visible": (images[:, 3] > 0).float().mean().item(),
        "thinnest_side": (dots.max(dim=0).values - dots.min(dim=0).values).min().item(),
        "gaps": gaps,
    }


def count_parts(path):
    """Count the parts in a 3D file without opening it in Blender, which can take minutes."""
    with open(path, "rb") as file:
        file.seek(12)
        length = struct.unpack("<I", file.read(4))[0]
        file.seek(20)
        return len(json.loads(file.read(length)).get("nodes", []))
