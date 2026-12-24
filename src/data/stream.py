import gzip
import json
import random
import tempfile
import time

import pandas as pd
from huggingface_hub import hf_hub_download
from huggingface_hub.errors import RemoteEntryNotFoundError
from torch.utils.data import IterableDataset, get_worker_info

TRELLIS = {
    "repo_id": "JeffreyXiang/TRELLIS-500K",
    "repo_type": "dataset",
    "revision": "288b06111bc4d06800293ab087989f852a632af2",
}
OBJAVERSE = {
    "repo_id": "allenai/objaverse",
    "repo_type": "dataset",
    "revision": "d77892b9b88fbd7967754d6f022fe8fe2bec15a9",
}


class UnusableObject(Exception):
    pass


def list_objects():
    good = pd.read_csv(hf_hub_download(filename="ObjaverseXL_sketchfab.csv", **TRELLIS))
    with gzip.open(hf_hub_download(filename="object-paths.json.gz", **OBJAVERSE)) as file:
        path_of = json.load(file)
    ids = good["file_identifier"].str.split("/").str[-1]
    return [path_of[id] for id in ids if id in path_of]


def download(path, folder):
    for _ in range(6):
        try:
            return hf_hub_download(filename=path, local_dir=folder, **OBJAVERSE)
        except RemoteEntryNotFoundError as error:
            raise UnusableObject(path) from error
        except Exception as error:
            print(f"Download failed, trying again in 60s: {error}")
            time.sleep(60)
    raise ConnectionError(f"Could not download {path}")


class ObjectStream(IterableDataset):
    """Download objects one at a time, prepare each for training, then delete its file."""

    def __init__(self, paths, prepare, download=download):
        self.paths = paths
        self.prepare = prepare
        self.download = download

    def __iter__(self):
        paths = list(self.paths)
        worker = get_worker_info()
        if worker:
            paths = paths[worker.id :: worker.num_workers]
        random.shuffle(paths)

        for path in paths:
            try:
                with tempfile.TemporaryDirectory() as folder:
                    file = self.download(path, folder)
                    sample = self.prepare(file)
            except UnusableObject as error:
                print(f"Skipped: {error}")
                continue
            yield sample
