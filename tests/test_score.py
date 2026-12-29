import pytest
import torch

from src.training.score import chamfer_distance, colour_error, mesh_points, overlap

SHAPE = torch.rand(2, 100, 3)


def test_perfect_copy_scores_zero():
    shuffled = SHAPE[:, torch.randperm(100)]
    assert chamfer_distance(shuffled, SHAPE).max() < 1e-6


def test_known_distance():
    predicted = torch.tensor([[[0.0, 0, 0]]])
    correct = torch.tensor([[[3.0, 4, 0], [0, 0, 1]]])

    extra = 1
    missing = (5 + 1) / 2

    assert chamfer_distance(predicted, correct).item() == (extra + missing) / 2


def ball(cells=64):
    line = (torch.arange(cells) + 0.5) / cells - 0.5
    return (torch.cartesian_prod(line, line, line).norm(dim=1) < 0.3).reshape((cells,) * 3)


def test_mesh_points_lie_on_the_surface():
    points = mesh_points(ball().float(), 500)
    assert points.shape == (500, 3)
    assert (points.norm(dim=1) - 0.3).abs().max() < 1 / 64


def test_an_empty_grid_gives_one_point_in_the_middle():
    assert torch.equal(mesh_points(torch.zeros(64, 64, 64), 500), torch.zeros(1, 3))


def test_overlap_is_shared_cells_over_all_cells():
    first = torch.tensor([[True, True, False, False]])
    second = torch.tensor([[False, True, True, False]])
    assert overlap(first, second).item() == pytest.approx(1 / 3)


def test_colour_error_counts_only_cells_with_dots():
    predicted = torch.zeros(1, 3, 2)
    correct = torch.tensor([[[0.5, 1.0]] * 3])
    assert colour_error(predicted, correct, torch.tensor([[True, False]])).item() == 0.5
