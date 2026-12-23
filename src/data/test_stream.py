from pathlib import Path

import pytest
import torch
from torch.utils.data import DataLoader

from src.data import stream
from src.data.stream import ObjectStream, UnusableObject

PATHS = [str(number) for number in range(20)]


def fake_download(path, folder):
    if path == "13":
        raise UnusableObject(path)
    file = Path(folder) / "object.glb"
    file.write_text(path)
    return file


def read_number(file):
    return torch.tensor(int(file.read_text()))


@pytest.mark.parametrize("workers", [0, 3])
def test_every_good_object_arrives_once(workers):
    loader = DataLoader(ObjectStream(PATHS, read_number, fake_download), num_workers=workers)
    first = [batch.item() for batch in loader]
    second = [batch.item() for batch in loader]
    assert sorted(first) == sorted(second) == [n for n in range(20) if n != 13]
    assert first != second  # new order each time


def test_files_are_deleted():
    files = list(ObjectStream(PATHS, lambda file: file, fake_download))
    assert len(files) == 19
    assert not any(file.parent.exists() for file in files)


def test_download_retries(monkeypatch):
    attempts = []

    def fails_once(**_):
        attempts.append(1)
        if len(attempts) == 1:
            raise ConnectionError
        return "object.glb"

    monkeypatch.setattr(stream, "hf_hub_download", fails_once)
    monkeypatch.setattr(stream.time, "sleep", lambda seconds: None)
    assert stream.download("object.glb", "folder") == "object.glb"
