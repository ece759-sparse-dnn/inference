import argparse
import functools
import gzip
import io
import tarfile
from pathlib import Path

import numpy as np
import pytest

from sdnn_tools import constants, convert, download, fetch, layout
from sdnn_tools import dataset as ds

from .conftest import TinyRaw

BIAS = -0.3
WEIGHT_FILES = ["weights_indptr", "weights_indices", "weights_values"]
IMAGE_FILES = ["images_indptr", "images_indices", "images_values"]


class NonSeekable(io.RawIOBase):
    """Byte stream that, like an HTTP body, can only be read forward."""

    def __init__(self, data: bytes):
        self._buf = io.BytesIO(data)

    def readable(self) -> bool:
        return True

    def readinto(self, b) -> int:
        return self._buf.readinto(b)


class FakeResponse:
    def __init__(self, data: bytes):
        self.content = data
        self.raw = io.BufferedReader(NonSeekable(data))

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


def make_tarball(members: list[tuple[str, bytes]]) -> bytes:
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as tar:
        top = tarfile.TarInfo("neuron4")
        top.type = tarfile.DIRTYPE
        tar.addfile(top)
        for name, data in members:
            info = tarfile.TarInfo(name)
            info.size = len(data)
            tar.addfile(info, io.BytesIO(data))
    return buf.getvalue()


def layer_members(raw: TinyRaw, order: list[int]) -> list[tuple[str, bytes]]:
    return [
        (
            f"neuron{raw.size}/n{raw.size}-l{k}.tsv",
            layout.raw_layer_tsv(raw.size, k).read_bytes(),
        )
        for k in order
    ]


def serve(monkeypatch, raw: TinyRaw, tarball: bytes) -> None:
    """Route download.fetch to in-memory copies of the tiny raw dataset."""
    n = raw.size
    categories = layout.raw_categories_tsv(n, 3).read_bytes()
    routes = {
        download.layers_url(size=n): tarball,
        download.images_url(size=n): gzip.compress(
            layout.raw_images_tsv(n).read_bytes()
        ),
    }
    for depth in constants.DEPTHS:
        routes[download.categories_url(size=n, depth=depth)] = categories
    monkeypatch.setattr(download, "fetch", lambda url: FakeResponse(routes[url]))


def run_fetch(raw: TinyRaw) -> None:
    fetch.fetch_dataset(
        raw.size,
        bias=BIAS,
        num_layers=len(raw.weights),
        nnz_per_row=raw.nnz_per_row,
    )


def load_bin(size: int, names: list[str]) -> dict[str, np.ndarray]:
    root = layout.bin_network_dir(size)
    return {name: np.load(root / f"{name}.npy") for name in names}


def test_fetch_matches_convert(monkeypatch, tiny_raw: TinyRaw):
    n = tiny_raw.size
    convert.convert_dataset(n, bias=BIAS, nnz_per_row=tiny_raw.nnz_per_row)
    expected = load_bin(n, WEIGHT_FILES + IMAGE_FILES)
    layout.bin_marker(n).unlink()

    serve(monkeypatch, tiny_raw, make_tarball(layer_members(tiny_raw, [3, 1, 2])))
    run_fetch(tiny_raw)

    actual = load_bin(n, WEIGHT_FILES + IMAGE_FILES)
    for name in expected:
        np.testing.assert_array_equal(actual[name], expected[name], err_msg=name)
    assert layout.bin_marker(n).exists()


def test_fetch_round_trips_through_load(monkeypatch, tiny_raw: TinyRaw):
    serve(monkeypatch, tiny_raw, make_tarball(layer_members(tiny_raw, [2, 3, 1])))
    run_fetch(tiny_raw)

    data = ds.load(tiny_raw.size)
    assert data.num_layers == len(tiny_raw.weights)
    np.testing.assert_array_equal(data.images.toarray(), tiny_raw.images)
    for i, w in enumerate(tiny_raw.weights):
        np.testing.assert_array_equal(data.layer(i).toarray(), w)
    assert sorted(data.categories) == constants.DEPTHS
    np.testing.assert_array_equal(data.categories[120], tiny_raw.categories[3])


@pytest.mark.parametrize(
    ("order", "match"), [([1, 3], "missing layers"), ([1, 2, 2, 3], "appears twice")]
)
def test_fetch_rejects_bad_layer_sets(monkeypatch, tiny_raw: TinyRaw, order, match):
    serve(monkeypatch, tiny_raw, make_tarball(layer_members(tiny_raw, order)))
    with pytest.raises(ValueError, match=match):
        run_fetch(tiny_raw)
    assert not layout.bin_marker(tiny_raw.size).exists()


def test_fetch_rejects_truncated_tarball(monkeypatch, tiny_raw: TinyRaw):
    tarball = make_tarball(layer_members(tiny_raw, [1, 2, 3]))
    serve(monkeypatch, tiny_raw, tarball[: len(tarball) // 2])
    with pytest.raises(fetch.TRANSIENT_ERRORS):
        run_fetch(tiny_raw)
    assert not layout.bin_marker(tiny_raw.size).exists()


def test_fetch_retries_after_transient_failure(monkeypatch, tiny_raw: TinyRaw):
    n = tiny_raw.size
    tarball = make_tarball(layer_members(tiny_raw, [1, 2, 3]))
    serve(monkeypatch, tiny_raw, tarball)
    good = download.fetch
    calls = {"layers": 0}

    def flaky(url: str) -> FakeResponse:
        if url == download.layers_url(size=n):
            calls["layers"] += 1
            if calls["layers"] == 1:
                return FakeResponse(tarball[: len(tarball) // 2])
        return good(url)

    monkeypatch.setattr(download, "fetch", flaky)
    monkeypatch.setitem(constants.BIAS, n, BIAS)
    monkeypatch.setattr(
        fetch,
        "fetch_dataset",
        functools.partial(
            fetch.fetch_dataset,
            num_layers=len(tiny_raw.weights),
            nnz_per_row=tiny_raw.nnz_per_row,
        ),
    )

    fetch.fetch(argparse.Namespace(s=[n], force=False, retries=1))
    assert calls["layers"] == 2
    assert layout.bin_marker(n).exists()


def test_convert_rejects_layer_gap(tiny_raw: TinyRaw, data_root: Path):
    layout.raw_layer_tsv(tiny_raw.size, 2).unlink()
    with pytest.raises(ValueError, match="not in 1..2"):
        convert.convert_dataset(
            tiny_raw.size, bias=BIAS, nnz_per_row=tiny_raw.nnz_per_row
        )
    assert not layout.bin_marker(tiny_raw.size).exists()
