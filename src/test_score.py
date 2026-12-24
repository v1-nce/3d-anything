import torch

from src.score import chamfer_distance

SHAPE = torch.rand(2, 100, 3)


def test_perfect_copy_scores_zero():
    shuffled = SHAPE[:, torch.randperm(100)]
    assert chamfer_distance(shuffled, SHAPE).max() < 1e-6


def test_known_distance():
    predicted = torch.tensor([[[0.0, 0, 0]]])
    correct = torch.tensor([[[3.0, 4, 0], [0, 0, 1]]])
    # extra dots: 1 away. missing dots: 5 and 1 away, so 3 on average
    assert chamfer_distance(predicted, correct).item() == 2
