"""Tests for the chunked (on-disk) band-math path, evaluated in-process."""

import gc
import shutil
import tempfile
from types import SimpleNamespace
from unittest import mock

import lark
import numpy as np
import pytest
from osgeo import gdal

import tests.context  # noqa: F401

from wiser.bandmath import BandMathChunkedFunctionError, BandMathMemoryError, VariableType, evaluator
from wiser.bandmath.analyzer import get_bandmath_expr_info
from wiser.bandmath.functions import get_builtin_functions
from wiser.raster.data_cache import DataCache
from wiser.raster.loader import RasterDataLoader


@pytest.fixture
def temp_folder(monkeypatch):
    folder = tempfile.mkdtemp()
    monkeypatch.setattr(evaluator, "TEMP_FOLDER_PATH", folder)
    yield folder
    gc.collect()
    shutil.rmtree(folder, ignore_errors=True)


def _job(expr, dataset, cache):
    variables = {"d": (VariableType.IMAGE_CUBE, dataset)}
    tree = lark.Lark.open(
        "bandmath.lark", rel_to=evaluator.__file__, start="expression", propagate_positions=True
    ).parse(expr)
    evaluator.UniqueIDAssigner().visit(tree)
    return evaluator.SingleBandMathJob(
        bandmath_expr=expr,
        expr_info=get_bandmath_expr_info(expr, variables, {}),
        result_name="chunked",
        cache=cache,
        lower_variables=variables,
        lower_functions=get_builtin_functions(),
        number_of_intermediates=1,
        tree=tree,
        use_synchronous_method=False,
        temp_folder_path=evaluator.TEMP_FOLDER_PATH,
    )


def _evaluate_one_band_per_chunk(job):
    return _read_written(evaluator.eval_singular_bandmath_expr_async(job, max_chunking_bytes=1)[1])


def _read_written(out_dataset):
    path = out_dataset.get_filepaths()[0]
    # Release the writer's GDAL handle so the data reaches disk.
    del out_dataset
    gc.collect()
    written = gdal.Open(path)
    values = written.ReadAsArray()
    written = None
    return values


CUBE = np.linspace(0.1, 1.0, 4 * 3 * 2, dtype=np.float32).reshape(4, 3, 2)


@pytest.mark.parametrize(
    "expr, expected",
    [
        ("d > 0.5", (CUBE > 0.5).astype(np.byte)),
        ("d + 1", CUBE + 1),
        ("d - 1", CUBE - 1),
        ("d * 2", CUBE * 2),
        ("d / 2", CUBE / 2),
        ("d ** 2", CUBE**2),
    ],
)
def test_numpy_backed_cube_one_band_per_chunk(temp_folder, expr, expected):
    cache = DataCache()
    dataset = RasterDataLoader().dataset_from_numpy_array(CUBE.copy(), cache)
    dataset.set_id(1)
    values = _evaluate_one_band_per_chunk(_job(expr, dataset, cache))
    np.testing.assert_allclose(values, expected, rtol=1e-6)


def test_evaluator_construction_error_propagates(temp_folder, monkeypatch):
    def fail(*args, **kwargs):
        raise RuntimeError("evaluator construction failed")

    monkeypatch.setattr(evaluator, "BandMathEvaluatorAsync", fail)
    cache = DataCache()
    dataset = RasterDataLoader().dataset_from_numpy_array(CUBE.copy(), cache)
    dataset.set_id(1)
    with pytest.raises(RuntimeError, match="evaluator construction failed"):
        evaluator.eval_singular_bandmath_expr_async(_job("d + 1", dataset, cache), max_chunking_bytes=1)


def _patch_available(available_bytes):
    return mock.patch("psutil.virtual_memory", return_value=SimpleNamespace(available=available_bytes))


def _numpy_dataset(cache):
    dataset = RasterDataLoader().dataset_from_numpy_array(CUBE.copy(), cache)
    dataset.set_id(1)
    return dataset


@pytest.mark.parametrize("expr", ["sin(d)", "sin(d) + 1", "arctan2(d, 2) * d"])
def test_function_call_refused_when_cube_splits_into_band_windows(temp_folder, expr):
    cache = DataCache()
    job = _job(expr, _numpy_dataset(cache), cache)
    # The 96-byte result exceeds 50 bytes available, so each band window is one band.
    with _patch_available(50):
        with pytest.raises(
            BandMathChunkedFunctionError, match=r"calls .*\(\), and the image cube is too large"
        ):
            evaluator.eval_singular_bandmath_expr(job)
        with pytest.raises(BandMathMemoryError, match="spatial or band subset"):
            evaluator.check_bandmath_memory(job)


def test_function_call_allowed_when_one_band_window_holds_the_cube(temp_folder):
    cache = DataCache()
    job = _job("sin(d)", _numpy_dataset(cache), cache)
    with _patch_available(10**12):
        assert evaluator.select_bandmath_chunking(job)[0]
        values = _read_written(evaluator.eval_singular_bandmath_expr(job)[1])
    np.testing.assert_allclose(values, np.sin(CUBE), rtol=1e-6)


def test_chunked_expression_without_function_still_evaluates(temp_folder):
    cache = DataCache()
    job = _job("d * 2 + 1", _numpy_dataset(cache), cache)
    with _patch_available(50):
        values = _read_written(evaluator.eval_singular_bandmath_expr(job)[1])
    np.testing.assert_allclose(values, CUBE * 2 + 1, rtol=1e-6)
