import sys

import pytest
import torch
from torch import nn

from src.model.grid import cell_centres, placement_of, to_world
from src.model.shape import ShapeModel, grid_distance, load_model
from src.training.train import fixed_pictures, learning_rate, main, score, train
from tests.test_batches import load, prepared_object


class FakeReader(nn.Module):
    """Stands in for DINOv3: a fixed description of each of the 16x16 patches."""

    width = 8

    def __init__(self):
        super().__init__()
        self.patches = nn.Conv2d(3, self.width, 16, stride=16).requires_grad_(False)

    def forward(self, pictures):
        return self.patches(pictures).flatten(2).transpose(1, 2)


def tiny_shape_model():
    return ShapeModel(FakeReader(), width=64, depth=1, channels=8)


@pytest.fixture
def one_object(tmp_path):
    torch.manual_seed(0)
    data = load(tmp_path, [prepared_object(torch.eye(3))])
    return data, {"objects": fixed_pictures(data, set(), 1)["objects"]}


def test_places_are_scored_apart(tmp_path):
    objects = [prepared_object(torch.eye(3), uid) for uid in ("b", "a", "house")]
    checks = fixed_pictures(load(tmp_path, objects), {"house"}, 1)
    second_picture_of_a = 13
    third_picture_of_house = 26

    assert checks["objects"].indices == [second_picture_of_a]
    assert checks["places"].indices == [third_picture_of_house]


def test_learning_rate_rises_then_falls():
    assert learning_rate(1, 0) == 0
    assert learning_rate(1, 0.05) == 1
    assert 0 < learning_rate(1, 0.5) < 1
    assert learning_rate(1, 1) == 0


def test_shape_model_learns_one_object(one_object, tmp_path):
    data, checks = one_object
    model = tiny_shape_model()
    before = score(model, checks["objects"], 1, 0, "cpu")

    fast = 3e-3
    train(model, data, checks, steps=40, batch=1, device="cpu", folder=tmp_path, rate=fast)

    saved = load_model(tmp_path / "best.pt", reader=model.reader)
    after = score(saved, checks["objects"], 1, 0, "cpu")

    assert after["overlap"] > 0.5 > before["overlap"]
    assert after["distance"] < before["distance"]
    assert after["colour"] < before["colour"]


def test_resume_carries_on(one_object, tmp_path, capsys):
    data, checks = one_object
    run = {"training": data, "checks": checks, "batch": 1, "device": "cpu", "folder": tmp_path}
    train(tiny_shape_model(), steps=2, **run)
    first = torch.load(tmp_path / "last.pt", weights_only=True)
    capsys.readouterr()

    model = tiny_shape_model()
    train(model, steps=3, resume=True, **run)
    second = torch.load(tmp_path / "last.pt", weights_only=True)

    assert first["step"] == 2
    assert second["step"] == 3
    assert second["seconds"] > first["seconds"]
    assert second["optimizer"]["state"][0]["step"] == 3
    assert capsys.readouterr().out.startswith("step 3 ")


def test_hours_end_a_run(one_object, tmp_path):
    data, checks = one_object
    train(tiny_shape_model(), data, checks, hours=1e-4, batch=1, device="cpu", folder=tmp_path)
    assert torch.load(tmp_path / "last.pt", weights_only=True)["seconds"] >= 0.36


def test_checkpoints_leave_out_the_picture_reader(one_object, tmp_path):
    data, checks = one_object
    train(tiny_shape_model(), data, checks, steps=1, batch=1, device="cpu", folder=tmp_path)
    for name in ("best.pt", "last.pt"):
        weights = torch.load(tmp_path / name, weights_only=True)["weights"]
        assert weights
        assert not any(key.startswith("reader.") for key in weights)


def test_a_new_run_never_replaces_a_trained_model(tmp_path, monkeypatch, capsys):
    (tmp_path / "best.pt").write_bytes(b"trained")
    command = f"train --samples none --steps 1 --batch 1 --save-to {tmp_path.as_posix()}"
    monkeypatch.setattr(sys, "argv", command.split())
    with pytest.raises(SystemExit):
        main()

    assert "already holds a trained model" in capsys.readouterr().err
    assert (tmp_path / "best.pt").read_bytes() == b"trained"


def test_distance_is_measured_in_the_dots_own_units():
    torch.manual_seed(0)
    ball = torch.randn(1, 16384, 3)
    ball = ball / ball.norm(dim=2, keepdim=True) * 0.3 + torch.tensor([0.1, -0.05, 0.0])
    placement = placement_of(ball)
    batch = {"placement": placement, "middle": torch.tensor([[[0.1, -0.05, 0.0]]])}
    batch |= {"longest": torch.full((1, 1, 1), 0.6), "dots": (ball - batch["middle"]) / 0.6}

    world = to_world(cell_centres(), placement)[0] - batch["middle"][0]
    right = (world.norm(dim=1) < 0.3).float().reshape(1, 64, 64, 64)
    small = (world.norm(dim=1) < 0.24).float().reshape(1, 64, 64, 64)

    assert grid_distance(right, batch) < 0.015

    gap_all_round = 0.3 - 0.24
    longest_side = 0.6
    assert abs(grid_distance(small, batch) - gap_all_round / longest_side) < 0.015
