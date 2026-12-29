import pytest
import torch

from src.training.score import colour_error, compare_shapes, mesh_points, overlap


def test_perfect_copy_has_no_gaps():
    shape = torch.rand(100, 3)
    shuffled = shape[torch.randperm(100)]
    front = shape[:, 2] > 0.5

    scores = compare_shapes(shuffled, shape, front)

    assert scores["close"] == 1
    assert scores["distance"] == scores["front"] == scores["back"] == 0


def test_known_gaps():
    predicted = torch.tensor([[0.0, 0, 0]])
    correct = torch.tensor([[3.0, 4, 0], [0, 0, 1]])
    in_sight = torch.tensor([True, False])

    scores = compare_shapes(predicted, correct, in_sight)

    extra = 1
    missing = (5 + 1) / 2
    assert scores["distance"] == (extra + missing) / 2
    assert scores["front"] == 5
    assert scores["back"] == 1
    assert scores["close"] == 0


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
