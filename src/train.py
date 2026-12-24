import argparse
import random
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from src.data.sample import make_sample
from src.data.split import split_objects
from src.data.stream import ObjectStream, list_objects, list_places
from src.model import SmallModel
from src.score import chamfer_distance


def prepare(paths, workers):
    """Turn objects into samples once and keep them in memory, so training never waits."""
    stream = DataLoader(
        ObjectStream(paths, make_sample), batch_size=None, num_workers=workers, in_order=False
    )
    # Without clone(), Linux keeps files open for every sample and runs out
    return [{name: tensor.clone() for name, tensor in sample.items()} for sample in stream]


def as_seen(sample, view):
    """One picture, and the dots turned to face its camera, so the answer matches the picture."""
    return sample["images"][view], sample["points"] @ sample["cameras"][view][:3, :3]


def make_batch(samples, size, device):
    """Pick random pictures, each with a random quarter of its dots, which halves training time."""
    images, points = [], []
    for sample in random.choices(samples, k=size):
        image, dots = as_seen(sample, random.randrange(len(sample["images"])))
        images.append(image)
        points.append(dots[torch.randperm(len(dots))[: len(dots) // 4]])
    return torch.stack(images).to(device), torch.stack(points).to(device)


@torch.no_grad()
def score(model, samples, device):
    """Average score over every picture of every object."""
    model.eval()
    total = 0
    for sample in samples:
        pairs = [as_seen(sample, view) for view in range(len(sample["images"]))]
        images, points = (torch.stack(group).to(device) for group in zip(*pairs, strict=True))
        total += chamfer_distance(model(images), points).mean().item()
    model.train()
    return total / len(samples)


def train(model, training, validation, steps, batch, device, save_to):
    """Improve the model step by step, and save it whenever its validation score is the best yet."""
    optimizer = torch.optim.Adam(model.parameters())
    best = float("inf")
    for step in range(1, steps + 1):
        images, points = make_batch(training, batch, device)
        loss = chamfer_distance(model(images), points).mean()
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        if step % max(1, steps // 10) and step != steps:
            continue
        scores = {name: score(model, samples, device) for name, samples in validation.items()}
        results = ", ".join(f"{name} {value:.4f}" for name, value in scores.items())
        print(f"step {step}: training {loss.item():.4f}, unseen {results}", flush=True)
        average = sum(scores.values()) / len(scores)
        if average < best:
            best = average
            torch.save(model.state_dict(), save_to)


def main():
    parser = argparse.ArgumentParser(description="Train the small model.")
    parser.add_argument("--objects", type=int, required=True, help="objects to learn from")
    parser.add_argument("--steps", type=int, required=True)
    parser.add_argument("--batch", type=int, default=32, help="pictures per step")
    parser.add_argument("--workers", type=int, default=2, help="copies of Blender to run at once")
    args = parser.parse_args()

    groups, places = split_objects(list_objects()), list_places()
    checks = max(1, args.objects // 10)
    unseen = {
        "objects": [path for path in groups["validation"] if path not in places][:checks],
        "places": [path for path in groups["validation"] if path in places][:checks],
    }
    training = prepare(groups["training"][: args.objects], args.workers)
    validation = {name: prepare(paths, args.workers) for name, paths in unseen.items()}
    print(f"{len(training)} training objects are ready", flush=True)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    Path("models").mkdir(exist_ok=True)
    model = SmallModel().to(device)
    train(model, training, validation, args.steps, args.batch, device, "models/small.pt")


if __name__ == "__main__":
    main()
