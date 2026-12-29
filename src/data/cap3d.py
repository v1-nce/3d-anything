import io
import json
import struct
import time
import urllib.parse
import zipfile
import zlib

import numpy as np
import torch
from huggingface_hub import get_session, hf_hub_url
from PIL import Image
from scipy.ndimage import distance_transform_edt

from src.model.grid import FINE_CELLS, OBJECT_SHARE

REVISION = "0f05a726ff7eb3db93444a4efc65f0552bce84a4"
IMAGE_ZIPS = [
    f"RenderedImage_perobj_zips/compressed_imgs_perobj_{number:03d}.zip" for number in range(53)
]
DOT_ZIPS = [f"PointCloud_pt_zips/compressed_pcs_pt_{number:02d}.zip" for number in range(5)]

PICTURES_PER_OBJECT = 12
DOTS_PER_OBJECT = 16384
PICTURE_PIXELS = 256
EMPTY_ALPHA = 5
NO_DEPTH = 65535

RETRY_SECONDS = [5, 10, 20, 40, 80, 160, 320]
ZIP_HEADER_BYTES = 30
HEADER_SLACK = 1024

_links = {}


class UnusableObject(Exception):
    pass


def fetch(name, start, size):
    """Ask for some bytes of a Cap3D file, waiting and trying again when the network fails."""
    for wait in [*RETRY_SECONDS, None]:
        try:
            return _fetch_once(name, start, size)
        except Exception as error:
            if wait is None:
                raise ConnectionError(f"cannot read {name}") from error

            print(f"Read failed, trying again in {wait}s: {type(error).__name__}", flush=True)
            time.sleep(wait)


def _fetch_once(name, start, size):
    link = _links.get(name) or _find_link(name)
    headers = {"Range": f"bytes={start}-{start + size - 1}"}
    response = get_session().get(link, headers=headers, timeout=60)

    link_expired = response.status_code in (401, 403)
    if link_expired:
        _links.pop(name, None)

    response.raise_for_status()
    if response.status_code != 206:
        raise OSError(f"asked for part of {name}, got status {response.status_code}")

    return response


def _find_link(name):
    """Ask Hugging Face once where a file is stored, as these questions are rate limited."""
    link = hf_hub_url("tiange/Cap3D", name, repo_type="dataset", revision=REVISION)

    while urllib.parse.urlsplit(link).netloc == "huggingface.co":
        response = get_session().get(
            link,
            headers={"Range": "bytes=0-0"},
            follow_redirects=False,
            timeout=60,
        )
        if not response.has_redirect_location:
            response.raise_for_status()
            break

        link = urllib.parse.urljoin(link, response.headers["location"])

    _links[name] = link
    return link


class RemoteFile(io.RawIOBase):
    """Let zipfile read the list of a Cap3D zip without downloading the zip."""

    def __init__(self, name):
        self.name = name
        self.place = 0

        response = fetch(name, 0, 1)
        self.size = int(response.headers["content-range"].split("/")[1])

    def seekable(self):
        return True

    def tell(self):
        return self.place

    def seek(self, offset, whence=io.SEEK_SET):
        starts = {io.SEEK_SET: 0, io.SEEK_CUR: self.place, io.SEEK_END: self.size}
        self.place = starts[whence] + offset

        return self.place

    def read(self, size=-1):
        if size < 0:
            size = self.size - self.place
        if size == 0 or self.place >= self.size:
            return b""

        data = fetch(self.name, self.place, size).content
        self.place += len(data)

        return data


def list_entries(name):
    """Say where in a Cap3D zip each object's file starts, so it can be read on its own."""
    with zipfile.ZipFile(RemoteFile(name)) as archive:
        entries = [entry for entry in archive.infolist() if not entry.is_dir()]

    places = {}
    for entry in entries:
        uid = entry.filename.split("/")[-1].rsplit(".", 1)[0]
        places[uid] = [
            entry.header_offset,
            entry.compress_size,
            entry.compress_type,
            len(entry.filename.encode()),
        ]

    return places


def read_entry(name, offset, size, method, name_length):
    header_room = ZIP_HEADER_BYTES + name_length + HEADER_SLACK
    data = fetch(name, offset, header_room + size).content

    name_and_extra = struct.unpack("<HH", data[26:ZIP_HEADER_BYTES])
    start = ZIP_HEADER_BYTES + sum(name_and_extra)
    body = data[start : start + size]
    if len(body) != size:
        raise UnusableObject("cut off in its zip")

    if method == zipfile.ZIP_STORED:
        return body
    return zlib.decompress(body, -zlib.MAX_WBITS)


def read_views(data):
    """Unpack an object's pictures, with how far away each pixel is and where the camera was."""
    archive = zipfile.ZipFile(io.BytesIO(data))
    names = set(archive.namelist())
    stems = sorted(name.removesuffix(".json") for name in names if name.endswith(".json"))

    views = []
    for stem in stems:
        is_complete = {f"{stem}.png", f"{stem}_depth.png"} <= names
        if not is_complete:
            continue

        picture = np.array(Image.open(io.BytesIO(archive.read(f"{stem}.png"))).convert("RGBA"))
        is_blank = picture[..., 3].max() < 128
        if is_blank:
            continue

        depth, camera = _read_depth(archive, stem)
        views.append(
            {
                "picture": picture,
                "depth": depth,
                "origin": np.array(camera["origin"], np.float32),
                "axes": np.array([camera["x"], camera["y"], camera["z"]], np.float32),
                "fov": camera["x_fov"],
            }
        )

    return views


def _read_depth(archive, stem):
    camera = json.loads(archive.read(f"{stem}.json"))
    raw = np.array(Image.open(io.BytesIO(archive.read(f"{stem}_depth.png"))))

    depth = raw.astype(np.float32) / NO_DEPTH * camera["max_depth"]
    depth[raw == NO_DEPTH] = np.inf

    return depth, camera


def read_cloud(data):
    return torch.load(io.BytesIO(data), weights_only=True).float().numpy()


def make_sample(uid, views, cloud):
    """Turn one object's views and coloured dots into what training reads."""
    if len(views) < PICTURES_PER_OBJECT:
        raise UnusableObject(f"only {len(views)} pictures that show something")
    if cloud.shape != (DOTS_PER_OBJECT, 6) or not np.isfinite(cloud).all():
        raise UnusableObject(f"bad dots of shape {cloud.shape}")

    dots, colours = cloud[:, :3], cloud[:, 3:]
    shown = views[:PICTURES_PER_OBJECT]
    turns = np.stack([turn_to_viewer(view) for view in shown])
    solid = carve(views, dots)

    return {
        "uid": uid,
        "pictures": draw_pictures(uid, shown),
        "turns": torch.from_numpy(turns),
        "solid": zlib.compress(np.packbits(solid).tobytes()),
        "dots": torch.from_numpy(dots.astype(np.float16)),
        "colours": torch.from_numpy(((colours + 1) * 127.5).round().clip(0, 255).astype("u1")),
    }


def draw_pictures(uid, views):
    same_light_every_run = zlib.crc32(uid.encode())
    random = np.random.default_rng(same_light_every_run)

    pictures = []
    for number, view in enumerate(views):
        is_shaded = number % 2 == 1
        picture = shade(view, random) if is_shaded else view["picture"]
        pictures.append(encode(crop(picture)))

    return pictures


def carve(views, dots):
    """Find the solid cells: those that no camera sees past, plus those holding a dot."""
    line = (np.arange(FINE_CELLS, dtype=np.float32) + 0.5) / FINE_CELLS - 0.5
    cells = np.stack(np.meshgrid(line, line, line, indexing="ij"), axis=-1).reshape(-1, 3)

    kept = np.arange(len(cells))
    for view in views:
        kept = kept[_may_be_solid(cells[kept], view)]

    solid = np.zeros(len(cells), bool)
    solid[kept] = True
    solid = solid.reshape(FINE_CELLS, FINE_CELLS, FINE_CELLS)

    x, y, z = ((dots + 0.5) * FINE_CELLS).astype(int).clip(0, FINE_CELLS - 1).T
    solid[x, y, z] = True

    return solid


def _may_be_solid(cells, view):
    rows, columns = view["depth"].shape
    zoom = _pixels_per_slope(view)

    right, down, forward = ((cells - view["origin"]) @ view["axes"].T).T
    column = np.floor(right / forward * zoom + columns / 2).clip(0, columns - 1).astype(np.int32)
    row = np.floor(down / forward * zoom + rows / 2).clip(0, rows - 1).astype(np.int32)

    half_a_cell = 0.5 / FINE_CELLS
    is_covered = view["picture"][row, column, 3] >= EMPTY_ALPHA
    is_behind_surface = forward >= view["depth"][row, column] - half_a_cell

    return is_covered & is_behind_surface


def _pixels_per_slope(view):
    columns = view["depth"].shape[1]
    return columns / 2 / np.tan(view["fov"] / 2)


def turn_to_viewer(view):
    """The turn that puts dots in the picture's frame: x right, y up, z towards the viewer."""
    right, down, forward = view["axes"]
    return np.stack([right, -down, -forward], axis=1)


def shade(view, random):
    """Light the flat colours from a random direction, so they look more like a photo."""
    light = np.array([random.uniform(-1, 1), random.uniform(-1, 0.3), -1], np.float32)
    light = light / np.linalg.norm(light)
    ambient = random.uniform(0.3, 0.6)

    brightness = ambient + (1 - ambient) * (_normals(view) @ light).clip(0)
    unknown = np.isnan(brightness)
    if unknown.all():
        return view["picture"]

    nearest = distance_transform_edt(unknown, return_distances=False, return_indices=True)
    brightness = brightness[tuple(nearest)]

    shaded = view["picture"].copy()
    shaded[..., :3] = shaded[..., :3] * brightness[..., None]

    return shaded


def _normals(view):
    """Which way the surface faces at each pixel, worked out from the depth."""
    depth = np.where(np.isfinite(view["depth"]), view["depth"], np.nan)
    rows, columns = depth.shape
    zoom = _pixels_per_slope(view)

    column, row = np.meshgrid(np.arange(columns) + 0.5, np.arange(rows) + 0.5)
    right = (column - columns / 2) / zoom * depth
    down = (row - rows / 2) / zoom * depth
    points = np.stack([right, down, depth], axis=-1).astype(np.float32)

    normals = np.cross(_slope(points, axis=0), _slope(points, axis=1))
    normals /= np.linalg.norm(normals, axis=-1, keepdims=True)

    return normals


def _slope(points, axis):
    """Step to the next pixel along the surface, using the side without a jump in depth."""
    step = np.diff(points, axis=axis)
    edge = np.full_like(points.take([0], axis=axis), np.nan)
    ahead = np.concatenate([step, edge], axis=axis)
    behind = np.concatenate([edge, step], axis=axis)

    ahead_is_smoother = np.abs(ahead[..., 2]) < np.abs(behind[..., 2])
    use_ahead = np.isnan(behind[..., 2]) | ahead_is_smoother

    return np.where(use_ahead[..., None], ahead, behind)


def crop(picture):
    """Put the object in the middle of a small square picture."""
    image = Image.fromarray(picture)
    left, top, right, bottom = image.getchannel("A").getbbox()

    side = round(max(right - left, bottom - top) / OBJECT_SHARE)
    x = (left + right - side) // 2
    y = (top + bottom - side) // 2
    square = image.crop((x, y, x + side, y + side))

    return square.resize((PICTURE_PIXELS, PICTURE_PIXELS), Image.Resampling.LANCZOS)


def encode(picture):
    file = io.BytesIO()
    picture.save(file, "WEBP", quality=90)

    return file.getvalue()
