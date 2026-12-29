import io
import json
import sys
import zipfile
import zlib
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from PIL import Image

from src.data import cap3d, prepare
from src.model.grid import FINE_CELLS

# Half the size of a box, blue but for its top right front corner
HALF = np.array([0.5, 0.2, 0.35], np.float32)
RED, BLUE = (220, 30, 30), (30, 30, 220)
SAMPLE_FORMATS = {
    "turns": ((12, 3, 3), torch.float32),
    "dots": ((16384, 3), torch.float16),
    "colours": ((16384, 3), torch.uint8),
}
SIDE = 256
FOV = 0.7
UID = "nyWUiK6zmxBM5xpmP6mc7ZcXO76"


def is_red(points):
    return (points[..., 0] > 0) & (points[..., 1] < 0) & (points[..., 2] > 0)


def photograph(direction):
    direction = np.array(direction, np.float32)
    direction /= np.linalg.norm(direction)
    forward = -direction
    up = np.array([0, 0, 1] if abs(direction[2]) < 0.9 else [0, 1, 0], np.float32)
    right = np.cross(forward, up)
    right /= np.linalg.norm(right)
    axes = np.stack([right, np.cross(forward, right), forward])
    origin = 2 * direction

    zoom = SIDE / 2 / np.tan(FOV / 2)
    line = (np.arange(SIDE, dtype=np.float32) + 0.5 - SIDE / 2) / zoom
    column, row = np.meshgrid(line, line)
    rays = np.stack([column, row, np.ones_like(column)], axis=-1) @ axes
    with np.errstate(divide="ignore"):
        ends = np.stack([(-HALF - origin) / rays, (HALF - origin) / rays])

    near, far = ends.min(0).max(-1), ends.max(0).min(-1)
    hit = near < far
    depth = np.where(hit, near, np.inf).astype(np.float32)

    points = origin + rays * np.where(hit, near, 0)[..., None]
    picture = np.zeros((SIDE, SIDE, 4), np.uint8)
    picture[hit, :3] = np.where(is_red(points)[hit][:, None], RED, BLUE)
    picture[hit, 3] = 255

    return {"picture": picture, "depth": depth, "origin": origin, "axes": axes, "fov": FOV}


@pytest.fixture(scope="module")
def views():
    directions = [(0, -1, 0), (0, 1, 0), (1, 0, 0), (-1, 0, 0), (0, 0, 1), (0, 0, -1)]
    directions += list(np.random.default_rng(0).normal(size=(8, 3)))
    return [photograph(direction) for direction in directions]


@pytest.fixture(scope="module")
def cloud():
    random = np.random.default_rng(1)
    points = random.uniform(-1, 1, (cap3d.DOTS_PER_OBJECT, 3)).astype(np.float32) * HALF
    side = random.integers(3, size=cap3d.DOTS_PER_OBJECT)
    rows = np.arange(cap3d.DOTS_PER_OBJECT)
    points[rows, side] = HALF[side] * random.choice([-1, 1], cap3d.DOTS_PER_OBJECT)
    colours = np.where(is_red(points)[:, None], RED, BLUE) / 127.5 - 1

    return np.concatenate([points, colours], axis=1).astype(np.float32)


@pytest.fixture(scope="module")
def sample(views, cloud):
    return cap3d.make_sample(UID, views, cloud)


def unpack(solid):
    bits = np.unpackbits(np.frombuffer(zlib.decompress(solid), np.uint8))
    return bits.reshape([FINE_CELLS] * 3).astype(bool)


def test_solid_grid_is_the_box(sample):
    line = (np.arange(FINE_CELLS) + 0.5) / FINE_CELLS - 0.5
    cells = np.stack(np.meshgrid(line, line, line, indexing="ij"), axis=-1)
    box = (np.abs(cells) < HALF).all(-1)
    solid = unpack(sample["solid"])

    assert (solid & box).sum() / (solid | box).sum() > 0.97


def test_front_view_keeps_left_right_up_and_down(views, cloud):
    turn = cap3d.turn_to_viewer(views[0])
    red_corner = np.array([HALF[0], -HALF[1], HALF[2]])

    assert np.allclose(red_corner @ turn, [HALF[0], HALF[2], HALF[1]])

    rows, columns = np.nonzero((views[0]["picture"][..., :3] == RED).all(-1))

    assert rows.max() <= SIDE / 2
    assert columns.min() >= SIDE / 2 - 1


def test_turned_dots_land_on_their_colour(views, cloud):
    zoom = SIDE / 2 / np.tan(FOV / 2)
    for view in views:
        turn = cap3d.turn_to_viewer(view)
        assert np.isclose(np.linalg.det(turn), 1)
        x, y, z = ((cloud[:, :3] - view["origin"]) @ turn).T
        assert (z < 0).all()
        column = (SIDE / 2 + x / -z * zoom).astype(int)
        row = (SIDE / 2 - y / -z * zoom).astype(int)
        distance = view["depth"][row, column]
        seen = np.abs(distance - -z) < 0.005
        assert seen.sum() > 1000
        colour = view["picture"][row[seen], column[seen], :3]
        painted = np.where(is_red(cloud[seen, :3])[:, None], RED, BLUE)
        assert (colour == painted).all(-1).mean() > 0.97


def test_crop_centres_the_object_and_fills_90_percent():
    picture = np.zeros((512, 512, 4), np.uint8)
    picture[10:110, 300:500] = 255
    alpha = np.array(cap3d.crop(picture))[..., 3]
    rows, columns = np.nonzero(alpha > 127)

    assert alpha.shape == (256, 256)
    assert columns.max() - columns.min() + 1 == pytest.approx(230, abs=2)
    assert rows.max() - rows.min() + 1 == pytest.approx(115, abs=2)
    assert (columns.max() + columns.min()) / 2 == pytest.approx(127.5, abs=1.5)
    assert (rows.max() + rows.min()) / 2 == pytest.approx(127.5, abs=1.5)


def test_shading_darkens_colours_and_keeps_alpha(views):
    view = views[-1]
    shaded = cap3d.shade(view, np.random.default_rng(0))

    assert (shaded[..., 3] == view["picture"][..., 3]).all()
    assert (shaded[..., :3] <= view["picture"][..., :3]).all()

    blue = (view["picture"][..., :3] == BLUE).all(-1)
    shades_of_blue = np.unique(shaded[blue, 2])

    assert len(shades_of_blue) > 1


def test_sample_has_the_shared_format(sample):
    assert sample["uid"] == UID
    assert len(sample["pictures"]) == 12

    for data in sample["pictures"]:
        picture = Image.open(io.BytesIO(data))
        assert (picture.format, picture.mode, picture.size) == ("WEBP", "RGBA", (256, 256))

    formats = {name: (sample[name].shape, sample[name].dtype) for name in SAMPLE_FORMATS}

    assert formats == SAMPLE_FORMATS


def test_too_few_pictures_or_bad_dots(views, cloud):
    with pytest.raises(cap3d.UnusableObject, match="pictures"):
        cap3d.make_sample(UID, views[:11], cloud)
    with pytest.raises(cap3d.UnusableObject, match="dots"):
        cap3d.make_sample(UID, views, cloud[:10])


def pack_views(views):
    file = io.BytesIO()
    with zipfile.ZipFile(file, "w") as archive:
        for number, view in enumerate(views):
            raw = np.where(np.isfinite(view["depth"]), view["depth"] / 5 * 65535, 65535)
            for name, pixels in ((".png", view["picture"]), ("_depth.png", raw.astype(np.uint16))):
                png = io.BytesIO()
                Image.fromarray(pixels).save(png, "PNG")
                archive.writestr(f"{number:05d}{name}", png.getvalue())
            camera = dict(zip("xyz", view["axes"].tolist(), strict=True))
            camera |= {"origin": view["origin"].tolist(), "x_fov": view["fov"], "max_depth": 5}
            archive.writestr(f"{number:05d}.json", json.dumps(camera))
        archive.writestr("info.json", "{}")
    return file.getvalue()


def test_views_are_read_back_without_the_blank_ones(views):
    blank = {**views[1], "picture": np.zeros_like(views[1]["picture"])}
    read = cap3d.read_views(pack_views([views[0], blank]))

    assert len(read) == 1
    assert np.allclose(read[0]["depth"], views[0]["depth"], atol=1e-4)
    assert np.allclose(read[0]["axes"], views[0]["axes"])


def test_reading_waits_and_keeps_no_link_until_one_works(monkeypatch):
    statuses = [429, 403, 206]
    links = []

    def refuse():
        raise OSError("refused")

    def get(url, **_):
        status = statuses.pop(0)
        reply = SimpleNamespace(status_code=status, content=b"ok", raise_for_status=refuse)
        if status < 400:
            reply.raise_for_status = lambda: None

        return reply

    def find_link(name):
        links.append(name)
        return "https://cdn.example/file"

    monkeypatch.setattr(cap3d, "get_session", lambda: SimpleNamespace(get=get))
    monkeypatch.setattr(cap3d, "_find_link", find_link)
    monkeypatch.setattr(cap3d, "_links", {})
    monkeypatch.setattr(cap3d.time, "sleep", lambda seconds: None)

    assert cap3d.fetch("a.zip", 0, 2).content == b"ok"
    assert len(links) == 3


def test_prepare_saves_groups_apart_skips_broken_objects_and_never_redoes_files(
    monkeypatch, tmp_path, views, cloud
):
    good, broken = UID, "f" * 32
    dots = io.BytesIO()
    torch.save(torch.from_numpy(cloud), dots)
    files = {name: io.BytesIO() for name in ("images.zip", "dots.zip")}
    with zipfile.ZipFile(files["images.zip"], "w", zipfile.ZIP_DEFLATED) as archive:
        archive.writestr(f"renders/{good}.zip", pack_views(views))
        archive.writestr(f"renders/{broken}.zip", b"not a zip")

    with zipfile.ZipFile(files["dots.zip"], "w") as archive:
        archive.writestr(f"pcs/{good}.pt", dots.getvalue())
        archive.writestr(f"pcs/{broken}.pt", dots.getvalue())

    def fetch(name, start, size):
        data = files[name].getvalue()
        headers = {"content-range": f"bytes 0-0/{len(data)}"}
        return SimpleNamespace(content=data[start : start + size], headers=headers)

    monkeypatch.setattr(cap3d, "fetch", fetch)
    monkeypatch.setattr(prepare, "IMAGE_ZIPS", ["images.zip"])
    monkeypatch.setattr(prepare, "DOT_ZIPS", ["dots.zip"])
    monkeypatch.setattr(
        prepare, "list_objects", lambda: [f"glbs/0/{u}.glb" for u in (good, broken)]
    )
    monkeypatch.setattr(
        prepare,
        "split_objects",
        lambda paths: {"test": paths, "validation": [], "training": paths[:1]},
    )
    command = f"prepare --part 0 --parts 1 --objects 1 --save-to {tmp_path.as_posix()}"
    monkeypatch.setattr(sys, "argv", command.split())
    prepare.main()

    saved = sorted(path.relative_to(tmp_path).as_posix() for path in tmp_path.rglob("*.*"))

    assert saved == ["index.json", "test/000.pt", "training/000.pt"]

    test = torch.load(tmp_path / "test/000.pt", weights_only=True)

    assert [sample["uid"] for sample in test] == [good]

    monkeypatch.setattr(prepare, "prepare_object", pytest.fail)
    prepare.main()
