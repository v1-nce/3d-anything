import numpy as np
import pytest
import torch
import trimesh
from PIL import ExifTags, Image

from src import make
from src.make import cut_out, make_object, read_photo

CAMERA_ON_ITS_SIDE = 6


def model_of_a_ball(images, placement):
    assert images.shape == (1, 4, 256, 256)
    assert images.dtype == torch.uint8
    assert placement.shape == (1, 3)

    line = (torch.arange(64) + 0.5) / 64 - 0.5
    x, y, z = torch.meshgrid(line, line, line, indexing="ij")
    logits = 100 * (0.4 - (x**2 + y**2 + z**2).sqrt())

    return logits[None], torch.full((1, 3, 64, 64, 64), 0.5)


def see_through(width, height, *boxes):
    picture = Image.new("RGBA", (width, height))
    for box in boxes:
        picture.paste((255, 0, 0, 255), box)
    return picture


def object_box(picture):
    return picture.getchannel("A").point(lambda alpha: 255 * (alpha > 127)).getbbox()


def test_photo_to_glb(tmp_path):
    see_through(40, 30, (5, 5, 25, 25)).save(tmp_path / "photo.png")
    picture = cut_out(read_photo(tmp_path / "photo.png"))
    make_object(picture, tmp_path / "new" / "object.glb", model_of_a_ball)
    (mesh,) = trimesh.load_scene(tmp_path / "new" / "object.glb").geometry.values()

    assert mesh.is_watertight
    assert mesh.extents == pytest.approx([0.8, 0.8, 0.8], abs=0.03)


def test_object_is_centred_and_fills_the_picture():
    picture = cut_out(see_through(600, 400, (50, 30, 250, 130)))

    assert picture.size == (256, 256)

    left, top, right, bottom = object_box(picture)

    assert [left, right] == pytest.approx([13, 243], abs=2)
    assert [top, bottom] == pytest.approx([70, 186], abs=2)


def test_only_the_main_object_is_kept_from_an_ordinary_photo(monkeypatch):
    mask = see_through(300, 200, (20, 20, 120, 120), (200, 150, 220, 170)).getchannel("A")
    monkeypatch.setattr(make, "find_object", lambda photo: mask)
    picture = cut_out(Image.new("RGBA", (300, 200), "green"))

    assert object_box(picture) == pytest.approx((13, 13, 243, 243), abs=2)


def test_no_object(monkeypatch):
    monkeypatch.setattr(make, "find_object", lambda photo: Image.new("L", photo.size, 10))
    with pytest.raises(ValueError, match="no object found"):
        cut_out(Image.new("RGBA", (30, 20), "white"))
    with pytest.raises(ValueError, match="no object found"):
        cut_out(Image.new("RGBA", (30, 20)))


def test_phone_rotation_is_respected(tmp_path):
    photo = Image.new("RGB", (40, 20))
    exif = photo.getexif()
    exif[ExifTags.Base.Orientation] = CAMERA_ON_ITS_SIDE
    photo.save(tmp_path / "photo.jpg", exif=exif)

    assert read_photo(tmp_path / "photo.jpg").size == (20, 40)


def test_sixteen_bit_grey_keeps_its_shade(tmp_path):
    Image.fromarray(np.full((4, 4), 32768, np.uint16)).save(tmp_path / "grey.png")
    assert read_photo(tmp_path / "grey.png").getpixel((0, 0)) == (128, 128, 128, 255)


def test_unreadable_photo(tmp_path):
    (tmp_path / "photo.jpg").write_bytes(b"not a picture")
    with pytest.raises(ValueError, match="cannot read the photo"):
        read_photo(tmp_path / "photo.jpg")
    with pytest.raises(ValueError, match="cannot read the photo"):
        read_photo(tmp_path / "missing.jpg")
