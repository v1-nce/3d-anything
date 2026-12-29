import argparse
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageOps
from scipy import ndimage

from src.data.cap3d import EMPTY_ALPHA, crop
from src.mesh import fit_outline, make_mesh, save_glb
from src.model.grid import usual_placement
from src.model.shape import load_model

WEIGHTS = "models/v1/best.pt"
OPAQUE_ALPHA = 128
SOFT_EDGE_PIXELS = 2

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
U2NET_SIZE = (320, 320)


def read_photo(path):
    try:
        photo = ImageOps.exif_transpose(Image.open(path))

        is_16_bit = photo.mode.startswith("I")
        if is_16_bit:
            photo = Image.fromarray((np.asarray(photo) >> 8).astype(np.uint8))

        return photo.convert("RGBA")
    except (OSError, ValueError, SyntaxError, Image.DecompressionBombError) as error:
        raise ValueError(f"cannot read the photo {path}: {error}") from error


def find_object(photo):
    from rembg import new_session

    session = new_session("u2net")
    inputs = session.normalize(photo, IMAGENET_MEAN, IMAGENET_STD, U2NET_SIZE)
    chance = session.inner_session.run(None, inputs)[0][0, 0]

    mask = Image.fromarray((chance.clip(0, 1) * 255).astype(np.uint8))
    return mask.resize(photo.size, Image.Resampling.LANCZOS)


def keep_largest_piece(alpha):
    labels, count = ndimage.label(alpha >= OPAQUE_ALPHA)
    if count == 0:
        return np.zeros_like(alpha)

    sizes = np.bincount(labels.ravel())[1:]
    largest = labels == sizes.argmax() + 1
    with_soft_edge = ndimage.binary_dilation(largest, iterations=SOFT_EDGE_PIXELS)

    return alpha * with_soft_edge


def cut_out(photo):
    pixels = np.array(photo)

    has_background = pixels[..., 3].min() >= OPAQUE_ALPHA
    if has_background:
        mask = np.array(find_object(photo.convert("RGB")))
        pixels[..., 3] = keep_largest_piece(mask)

    is_empty = pixels[..., 3] < EMPTY_ALPHA
    pixels[is_empty, 3] = 0

    if pixels[..., 3].max() < OPAQUE_ALPHA:
        raise ValueError("no object found: try a photo where one object stands out")

    return crop(pixels)


@torch.inference_mode()
def make_object(picture, glb_path, model, device="cpu"):
    images = torch.from_numpy(np.array(picture)).permute(2, 0, 1)[None].to(device)
    logits, colour = model(images, usual_placement(device))

    chance = fit_outline(logits[0].sigmoid().cpu().numpy(), picture)
    mesh = make_mesh(chance, colour[0].cpu().numpy(), picture)

    Path(glb_path).parent.mkdir(parents=True, exist_ok=True)
    save_glb(mesh, glb_path)


def main():
    parser = argparse.ArgumentParser(description="Make a coloured 3D object from one photo.")
    parser.add_argument("photo", type=Path)
    parser.add_argument("object", type=Path, help="the .glb file to write")
    parser.add_argument("--weights", type=Path, default=WEIGHTS, help="the trained model")
    args = parser.parse_args()

    if not args.weights.exists():
        sys.exit(f"error: no trained model at {args.weights}")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    try:
        picture = cut_out(read_photo(args.photo))
        model = load_model(args.weights, device)
        make_object(picture, args.object, model, device)
    except ValueError as error:
        sys.exit(f"error: {error}")

    print(f"Saved {args.object}")


if __name__ == "__main__":
    main()
