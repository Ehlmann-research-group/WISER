"""Stretch equality on the pure-Python and numba paths.

``RasterView.set_display_bands`` compares each channel's old and new stretch (or
``None``) to decide which channels to redraw, so ``==`` and ``!=`` must work for
every stretch type, against any other stretch or ``None``, on both paths.  Two
stretches are equal when they are the same class with the same parameters; the
pure-Python and numba variants of a stretch are different classes.
"""

import numpy as np
import pytest

import tests.context  # noqa: F401 -- adds src/ to sys.path

from wiser.raster import stretch as st
from wiser.utils.numba_wrapper import NUMBA_AVAILABLE

_BINS = np.array([1, 2, 3, 4])
_EDGES = np.linspace(0.0, 1.0, 5)

# name -> (build a stretch, build one with different parameters or None)
_KINDS = {
    "base": (st.StretchBase, None),
    "base_numba": (st.StretchBaseUsingNumba, None),
    "linear": (lambda: st.StretchLinear(0.1, 0.9), lambda: st.StretchLinear(0.2, 0.9)),
    "linear_numba": (
        lambda: st.StretchLinearUsingNumba(0.1, 0.9),
        lambda: st.StretchLinearUsingNumba(0.2, 0.9),
    ),
    "equalize": (
        lambda: st.StretchHistEqualize(_BINS, _EDGES),
        lambda: st.StretchHistEqualize(_BINS[::-1], _EDGES),
    ),
    "equalize_numba": (
        lambda: st.StretchHistEqualizeUsingNumba(_BINS, _EDGES),
        lambda: st.StretchHistEqualizeUsingNumba(_BINS[::-1], _EDGES),
    ),
    "sqrt": (st.StretchSquareRoot, None),
    "sqrt_numba": (st.StretchSquareRootUsingNumba, None),
    "log2": (st.StretchLog2, None),
    "log2_numba": (st.StretchLog2UsingNumba, None),
    "decorrelation": (st.StretchDecorrelation, None),
    "composite": (
        lambda: st.StretchComposite(st.StretchSquareRoot(), st.StretchLinear(0.1, 0.9)),
        lambda: st.StretchComposite(st.StretchSquareRoot(), st.StretchLinear(0.2, 0.9)),
    ),
    "composite_numba": (
        lambda: st.StretchComposite(st.StretchSquareRootUsingNumba(), st.StretchLinearUsingNumba(0.1, 0.9)),
        lambda: st.StretchComposite(st.StretchSquareRootUsingNumba(), st.StretchLinearUsingNumba(0.2, 0.9)),
    ),
}


@pytest.mark.parametrize("kind", list(_KINDS))
def test_equal_parameters_compare_equal(kind):
    build, _ = _KINDS[kind]
    a, b = build(), build()
    assert a == a
    assert a == b and not (a != b)


@pytest.mark.parametrize("kind", [k for k, (_, other) in _KINDS.items() if other is not None])
def test_different_parameters_compare_unequal(kind):
    build, other = _KINDS[kind]
    a, b = build(), other()
    assert a != b and not (a == b)


@pytest.mark.parametrize("kind", list(_KINDS))
@pytest.mark.parametrize("other", list(_KINDS) + ["none"])
def test_other_kinds_and_none_compare_unequal(kind, other):
    if kind == other:
        pytest.skip("same kind")
    a = _KINDS[kind][0]()
    b = None if other == "none" else _KINDS[other][0]()
    if not NUMBA_AVAILABLE and kind.replace("_numba", "") == other.replace("_numba", ""):
        pytest.skip("without numba the numba variant is the pure-Python class")
    assert a != b and not (a == b)
    assert b != a and not (b == a)
