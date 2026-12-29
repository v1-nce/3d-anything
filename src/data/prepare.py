import argparse
import json
import os
import time
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from itertools import batched
from pathlib import Path

import torch

from src.data.cap3d import (
    DOT_ZIPS,
    IMAGE_ZIPS,
    list_entries,
    make_sample,
    read_cloud,
    read_entry,
    read_views,
)
from src.data.objects import list_objects, split_objects

OBJECTS_PER_FILE = 500


def build_index(paths):
    """List where the pictures and dots of every object with both are, for each group."""
    with ThreadPoolExecutor(8) as pool:
        images = _find_objects(IMAGE_ZIPS, pool)
        dots = _find_objects(DOT_ZIPS, pool)

    index = {}
    for group, group_paths in split_objects(paths).items():
        uids = [Path(path).stem for path in group_paths]
        index[group] = [
            [uid, images[uid], dots[uid]] for uid in uids if uid in images and uid in dots
        ]

    return index


def _find_objects(zips, pool):
    listings = zip(zips, pool.map(list_entries, zips), strict=True)
    return {uid: [name, *place] for name, entries in listings for uid, place in entries.items()}


def load_index(folder):
    path = folder / "index.json"
    if path.exists():
        return json.loads(path.read_text())

    index = build_index(list_objects())
    save(path, lambda file: file.write_text(json.dumps(index)))

    return index


def save(path, write):
    """Write under a temporary name first, so a file that exists is always complete."""
    path.parent.mkdir(parents=True, exist_ok=True)

    temporary = path.with_name(f"{path.name}.{os.getpid()}.tmp")
    write(temporary)
    temporary.replace(path)


def plan_files(index, objects):
    chosen = {**index, "training": index["training"][:objects]}

    files = []
    for group, records in chosen.items():
        same_zip_together = sorted(records, key=lambda record: record[1][:2])
        for number, part in enumerate(batched(same_zip_together, OBJECTS_PER_FILE)):
            files.append((f"{group}/{number:03d}.pt", part))

    return files


def prepare_object(record):
    uid, image_place, dot_place = record

    try:
        views = read_views(read_entry(*image_place))
        cloud = read_cloud(read_entry(*dot_place))
        return make_sample(uid, views, cloud)
    except ConnectionError:
        raise
    except Exception as error:
        print(f"Skipped {uid}: {type(error).__name__}: {error}", flush=True)
        return None


def prepare_file(path, records, pool):
    start = time.monotonic()
    samples = [sample for sample in pool.map(prepare_object, records) if sample]
    save(path, partial(torch.save, samples))

    minutes = (time.monotonic() - start) / 60
    kilobytes = path.stat().st_size / max(1, len(samples)) / 1000
    print(
        f"{path.parent.name}/{path.name}: {len(samples)} saved, "
        f"{len(records) - len(samples)} skipped, "
        f"{len(samples) / minutes:.0f} a minute, {kilobytes:.0f} kB each",
        flush=True,
    )


def main():
    parser = argparse.ArgumentParser(description="Prepare Cap3D objects for training.")
    parser.add_argument("--part", type=int, required=True, help="which share to do, from 0")
    parser.add_argument("--parts", type=int, required=True, help="how many shares there are")
    parser.add_argument("--objects", type=int, required=True, help="training objects in total")
    parser.add_argument("--save-to", type=Path, required=True)
    args = parser.parse_args()

    files = plan_files(load_index(args.save_to), args.objects)
    own_share = files[args.part :: args.parts]

    with ThreadPoolExecutor(2 * os.process_cpu_count()) as pool:
        for name, records in own_share:
            path = args.save_to / name
            if path.exists():
                continue

            prepare_file(path, records, pool)


if __name__ == "__main__":
    main()
