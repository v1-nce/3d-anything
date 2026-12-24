import torch


def chamfer_distance(predicted, correct):
    """Average gap between two shapes made of dots, where 0.01 is 1% of the object's length.

    Every dot is matched to the nearest dot in the other shape, in both directions.
    """
    return torch.stack([_gap(*pair) for pair in zip(predicted, correct, strict=True)])


def _gap(predicted, correct):
    with torch.no_grad():
        distances = torch.cdist(predicted, correct)
        nearest_correct = correct[distances.argmin(dim=1)]
        nearest_predicted = distances.argmin(dim=0)
    extra = (predicted - nearest_correct).norm(dim=1).mean()
    missing = (predicted[nearest_predicted] - correct).norm(dim=1).mean()
    return (extra + missing) / 2
