import torch

from src.model import SmallModel
from src.train import as_seen, score, train


def fake_sample():
    """A flat square of dots, with a picture of the same square."""
    image = torch.zeros(4, 256, 256, dtype=torch.uint8)
    image[:, 64:192, 64:192] = 255
    points = torch.cat([torch.rand(400, 2) - 0.5, torch.zeros(400, 1)], dim=1)
    return {"images": image[None], "cameras": torch.eye(4)[None], "points": points}


def test_dots_turn_to_face_the_camera():
    sample = fake_sample()
    # This camera looks from the +x side, so what is at +x is nearest to it (+z)
    sample["cameras"][0, :3, :3] = torch.tensor([[0.0, 0, 1], [1, 0, 0], [0, 1, 0]])
    sample["points"] = torch.tensor([[0.5, 0, 0]])
    assert torch.allclose(as_seen(sample, 0)[1], torch.tensor([[0.0, 0, 0.5]]))


def test_model_learns_one_object_and_is_saved(tmp_path):
    torch.manual_seed(0)
    samples, model = [fake_sample()], SmallModel(dots=400)
    before = score(model, samples, "cpu")
    train(model, samples, {"objects": samples}, 40, 2, "cpu", tmp_path / "small.pt")
    saved = SmallModel(dots=400)
    saved.load_state_dict(torch.load(tmp_path / "small.pt"))
    assert score(saved, samples, "cpu") < before / 2
