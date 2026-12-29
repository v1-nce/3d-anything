import argparse
import math
import sys
import time
from pathlib import Path

import torch
from torch.utils.data import DataLoader, RandomSampler, Subset

from src.data.batches import PreparedObjects, to_viewer
from src.data.objects import list_places
from src.model.shape import ShapeModel, load_weights, trained_weights

PEAK_RATE = 1e-4
WARM_UP_SHARE = 0.05
WEIGHT_DECAY = 0.05
LONGEST_GRADIENT = 1.0
CHECKS = 10
CHECK_OBJECTS = 200


def learning_rate(peak, progress):
    """Rise in a straight line to the peak, then fall along a half cosine to zero."""
    if progress < WARM_UP_SHARE:
        return peak * progress / WARM_UP_SHARE

    fall = (progress - WARM_UP_SHARE) / (1 - WARM_UP_SHARE)
    return peak * (1 + math.cos(math.pi * fall)) / 2


def load_group(folder, name):
    return PreparedObjects(sorted((folder / name).glob("*.pt")))


def fixed_pictures(prepared, places, count):
    """One unchanging picture of each of a few objects, so that scores can be compared.

    Buildings and places are kept apart from other objects, as they are harder.
    """
    uids, views = prepared.uids, prepared.views
    order = sorted(range(len(uids)), key=uids.__getitem__)
    groups = {
        "objects": [i for i in order if uids[i] not in places],
        "places": [i for i in order if uids[i] in places],
    }

    return {
        name: Subset(prepared, [i * views + i % views for i in numbers[:count]])
        for name, numbers in groups.items()
        if numbers
    }


def on_device(batch, device):
    moved = {name: value.to(device, non_blocking=True) for name, value in batch.items()}
    return to_viewer(moved)


def half_precision(device):
    return torch.autocast(device, dtype=torch.float16, enabled=device == "cuda")


@torch.no_grad()
def score(model, pictures, batch, workers, device):
    model.eval()

    results = {}
    for items in DataLoader(pictures, batch_size=batch, num_workers=workers):
        items = on_device(items, device)
        with half_precision(device):
            scores = model.score(items)

        for name, values in scores.items():
            results.setdefault(name, []).append(values)

    model.train()

    return {name: torch.cat(values).nanmean().item() for name, values in results.items()}


def save(path, checkpoint):
    """Write to a second file first, so a job that is stopped midway leaves the old file whole."""
    part = path.with_suffix(".part")
    torch.save(checkpoint, part)
    part.replace(path)


def improve(model, items, optimizer, scaler, device):
    with half_precision(device):
        loss = model.loss(items)

    optimizer.zero_grad()
    scaler.scale(loss).backward()

    scaler.unscale_(optimizer)
    torch.nn.utils.clip_grad_norm_(model.parameters(), LONGEST_GRADIENT)

    scaler.step(optimizer)
    scaler.update()

    return loss.detach()


def endless_batches(training, batch, workers, device):
    anything = RandomSampler(training, replacement=True, num_samples=sys.maxsize)
    loader = DataLoader(
        training,
        batch_size=batch,
        sampler=anything,
        num_workers=workers,
        pin_memory=device == "cuda",
    )
    return iter(loader)


def describe(scores):
    groups = []
    for name, values in scores.items():
        numbers = ", ".join(f"{what} {value:.4f}" for what, value in values.items())
        groups.append(f"{name} {numbers}")

    return "; ".join(groups)


def train(
    model,
    training,
    checks,
    *,
    batch,
    device,
    folder,
    steps=None,
    hours=None,
    workers=0,
    resume=False,
    rate=PEAK_RATE,
):
    """Improve the model until the steps or hours run out, and keep the best and last versions.

    The checks are named groups of pictures to score. Their average distance picks the best.
    """
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)

    model.to(device).train()
    learned = [weight for weight in model.parameters() if weight.requires_grad]
    optimizer = torch.optim.AdamW(learned, lr=rate, weight_decay=WEIGHT_DECAY)
    scaler = torch.amp.GradScaler(device, enabled=device == "cuda")
    step, seconds_before, best = 0, 0.0, float("inf")

    if resume:
        saved = torch.load(folder / "last.pt", map_location=device, weights_only=True)
        load_weights(model, saved["weights"])
        optimizer.load_state_dict(saved["optimizer"])
        scaler.load_state_dict(saved["scaler"])
        step, seconds_before, best = saved["step"], saved["seconds"], saved["best"]

    batches = endless_batches(training, batch, workers, device)
    start = time.monotonic()

    def seconds_spent():
        return seconds_before + time.monotonic() - start

    def progress():
        if steps:
            return step / steps
        return min(1, seconds_spent() / (hours * 3600))

    done = progress()
    while done < 1:
        check = int(done * CHECKS)
        check_start = time.monotonic()
        first_step = step
        total_loss, waited = 0, 0.0

        while done < 1 and int(done * CHECKS) == check:
            asked = time.monotonic()
            items = next(batches)
            waited += time.monotonic() - asked

            for group in optimizer.param_groups:
                group["lr"] = learning_rate(rate, done)

            total_loss += improve(model, on_device(items, device), optimizer, scaler, device)
            step += 1
            done = progress()

        count = step - first_step
        loss = total_loss.item() / count
        took = time.monotonic() - check_start

        scores = {
            name: score(model, pictures, batch, workers, device)
            for name, pictures in checks.items()
        }
        print(
            f"step {step} ({done:.0%}): loss {loss:.4f}; {describe(scores)}; "
            f"{count * batch / took:.0f} pictures/s, {waited / took:.0%} of it waiting for data",
            flush=True,
        )

        checkpoint = {"settings": model.settings, "weights": trained_weights(model)}
        distance = sum(values["distance"] for values in scores.values()) / len(scores)
        if distance < best:
            best = distance
            save(folder / "best.pt", checkpoint)

        state = {
            "optimizer": optimizer.state_dict(),
            "scaler": scaler.state_dict(),
            "step": step,
            "seconds": seconds_spent(),
            "best": best,
        }
        save(folder / "last.pt", checkpoint | state)


def main():
    parser = argparse.ArgumentParser(description="Train the model on prepared objects.")
    parser.add_argument("--samples", type=Path, required=True, help="folder of prepared objects")
    length = parser.add_mutually_exclusive_group(required=True)
    length.add_argument("--steps", type=int)
    length.add_argument("--hours", type=float, help="length of the whole run, over all resumes")
    parser.add_argument("--batch", type=int, required=True, help="pictures per step")
    parser.add_argument("--workers", type=int, default=8, help="processes that unpack pictures")
    parser.add_argument("--save-to", type=Path, required=True, help="new folder, such as models/v2")
    parser.add_argument("--resume", action="store_true", help="carry on from the last checkpoint")
    args = parser.parse_args()

    would_replace_model = (args.save_to / "best.pt").exists() and not args.resume
    if would_replace_model:
        parser.error(f"{args.save_to} already holds a trained model: pick a new folder")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    training = load_group(args.samples, "training")
    validation = load_group(args.samples, "validation")
    places = {Path(path).stem for path in list_places()}
    checks = fixed_pictures(validation, places, CHECK_OBJECTS)
    print(f"{len(training.places)} training objects, {len(validation.places)} to check", flush=True)

    train(
        ShapeModel(),
        training,
        checks,
        batch=args.batch,
        device=device,
        folder=args.save_to,
        steps=args.steps,
        hours=args.hours,
        workers=args.workers,
        resume=args.resume,
    )


if __name__ == "__main__":
    main()
