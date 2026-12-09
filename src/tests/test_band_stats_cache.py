"""Band min/max statistics are computed once per (band, data ignore value).

The display normalization of a band needs its min and max.  Scanning the full band
for them on every render is a large share of render time on big images, so the
dataset caches them; the cache must be keyed so a lookup finds what was stored, and
so a different data ignore value (which changes which pixels count) recomputes.
"""

from pathlib import Path

import numpy as np
import pytest

import tests.context  # noqa: F401 -- adds src/ to sys.path

import wiser.raster.dataset as dsmod
from wiser.raster.loader import RasterDataLoader

pytestmark = [pytest.mark.functional]

_DATASETS = Path(__file__).resolve().parent / ".." / "test_utils" / "test_datasets"
_DATA_IGNORE_HDR = (_DATASETS / "caltech_425_6_6_data_ignore.hdr").resolve()
_BAND = 64


class _CountingNumpy:
    """Stands in for ``numpy`` in the dataset module, counting band min scans."""

    def __init__(self):
        self.nanmin_calls = 0

    def nanmin(self, *args, **kwargs):
        self.nanmin_calls += 1
        return np.nanmin(*args, **kwargs)

    def __getattr__(self, name):
        return getattr(np, name)


@pytest.fixture
def counting_np(monkeypatch):
    counter = _CountingNumpy()
    monkeypatch.setattr(dsmod, "np", counter)
    return counter


def _load():
    # No data cache, so every call reaches the band-stats cache.
    ds = RasterDataLoader().load_from_file(str(_DATA_IGNORE_HDR))[0]
    assert ds.get_cache() is None
    assert ds.get_data_ignore_value() == -9999.0
    return ds


def test_normalized_band_computes_min_max_once(counting_np):
    ds = _load()
    first = ds.get_band_data_normalized(_BAND)
    second = ds.get_band_data_normalized(_BAND)

    assert counting_np.nanmin_calls == 1
    np.testing.assert_array_equal(first, second)


def test_band_stats_and_normalized_band_share_the_cache(counting_np):
    ds = _load()
    stats = ds.get_band_stats(_BAND)
    calls = counting_np.nanmin_calls

    ds.get_band_data_normalized(_BAND)
    assert counting_np.nanmin_calls == calls
    again = ds.get_band_stats(_BAND)
    assert (again.get_min(), again.get_max()) == (stats.get_min(), stats.get_max())


def test_changing_ignore_value_recomputes_stats(counting_np):
    ds = _load()
    ds.get_band_data_normalized(_BAND)
    stats_before = ds.get_band_stats(_BAND)
    assert counting_np.nanmin_calls == 1

    raw = np.asarray(ds._impl.get_band_data(_BAND), dtype=np.float64)
    valid = raw[raw != -9999.0]
    new_ignore = float(valid.min())
    ds.set_data_ignore_value(new_ignore)

    normalized = ds.get_band_data_normalized(_BAND)
    stats_after = ds.get_band_stats(_BAND)
    assert counting_np.nanmin_calls == 2

    remaining = raw[raw != new_ignore]
    assert stats_after.get_min() != stats_before.get_min()
    assert np.isclose(stats_after.get_min(), remaining.min())
    assert np.isclose(stats_after.get_max(), remaining.max())
    assert np.isclose(normalized.compressed().min(), 0.0)


def test_cache_band_stats_writes_under_band_and_ignore_value(counting_np):
    ds = _load()
    raw = np.asarray(ds._impl.get_band_data(_BAND))
    ds.cache_band_stats(_BAND, raw)
    assert set(ds._cached_band_stats) == {(_BAND, -9999.0)}
    assert counting_np.nanmin_calls == 1

    # get_band_stats reads what cache_band_stats wrote.
    stats = ds.get_band_stats(_BAND)
    assert counting_np.nanmin_calls == 1
    assert stats.get_min() == raw[raw != -9999.0].min()

    # Under another ignore value the entry does not apply.
    ds.set_data_ignore_value(float(stats.get_min()))
    ds.cache_band_stats(_BAND, raw)
    assert set(ds._cached_band_stats) == {(_BAND, -9999.0), (_BAND, float(stats.get_min()))}
    assert counting_np.nanmin_calls == 2


def _inf_band_dataset(band0):
    arr = np.zeros((2, 4, 5), dtype=np.float32)
    arr[0] = band0
    return RasterDataLoader().dataset_from_numpy_array(arr)


def _inf_dominated_band():
    band = np.full((4, 5), np.inf, dtype=np.float32)
    band[::2] = -np.inf
    band[1, :2] = (2.0, 7.0)
    return band


@pytest.mark.parametrize("first", ["get_band_stats", "get_band_data", "get_band_data_normalized"])
def test_inf_dominated_band_stats_are_its_finite_range(first):
    ds = _inf_band_dataset(_inf_dominated_band())
    getattr(ds, first)(0)
    stats = ds.get_band_stats(0)
    assert (stats.get_min(), stats.get_max()) == (2.0, 7.0)


@pytest.mark.parametrize("first", ["get_band_stats", "get_band_data", "get_band_data_normalized"])
@pytest.mark.parametrize("value", [np.inf, -np.inf])
def test_all_inf_band_has_no_stats_range(first, value):
    ds = _inf_band_dataset(value)
    getattr(ds, first)(0)
    stats = ds.get_band_stats(0)
    assert np.isnan(stats.get_min()) and np.isnan(stats.get_max())


@pytest.mark.parametrize(
    "band",
    [
        np.ma.masked_all((4, 5), dtype=np.float32),
        np.zeros((0, 5), dtype=np.float32),
        np.ma.masked_array(np.zeros((0, 5), dtype=np.float32)),
    ],
    ids=["all-masked", "empty", "empty-masked"],
)
def test_band_with_no_unmasked_value_has_no_range(band):
    band_min, band_max = dsmod.finite_min_max(band)
    assert np.isnan(band_min) and np.isnan(band_max)


@pytest.mark.parametrize("first", ["get_band_stats", "get_band_data", "get_band_data_normalized"])
def test_band_all_data_ignore_value_has_no_stats_range(first):
    ds = _inf_band_dataset(-9999.0)
    ds.set_data_ignore_value(-9999.0)
    getattr(ds, first)(0)
    stats = ds.get_band_stats(0)
    assert np.isnan(stats.get_min()) and np.isnan(stats.get_max())
