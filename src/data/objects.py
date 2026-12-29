import gzip
import json
import random

import pandas as pd
from huggingface_hub import hf_hub_download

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
PLACE_WORDS = r"\b(?:house|building|room|bedroom|island|village|city|scene)s?\b"
HELD_OUT = 1000


def read_list():
    objects = pd.read_csv(hf_hub_download(filename="ObjaverseXL_sketchfab.csv", **TRELLIS))

    with gzip.open(hf_hub_download(filename="object-paths.json.gz", **OBJAVERSE)) as file:
        path_of = json.load(file)

    uids = objects["file_identifier"].str.split("/").str[-1]
    objects["path"] = uids.map(path_of)

    return objects.dropna(subset="path")


def list_objects():
    return read_list()["path"].tolist()


def list_places():
    objects = read_list().dropna(subset="captions")

    longest_caption = objects["captions"].map(json.loads).str[0].astype(str)
    is_place = longest_caption.str.contains(PLACE_WORDS, case=False)

    return set(objects.loc[is_place, "path"])


def split_objects(paths):
    """Split objects into three groups that share nothing. The same list gives the same groups."""
    shuffled = random.Random(0).sample(sorted(paths), len(paths))

    return {
        "test": shuffled[:HELD_OUT],
        "validation": shuffled[HELD_OUT : 2 * HELD_OUT],
        "training": shuffled[2 * HELD_OUT :],
    }
