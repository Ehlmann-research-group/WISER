"""Equality of the pure-Python stretch classes.

``RasterView._detect_joint_stretch`` compares each channel's joint stretch (or
``None``) by value.  Two stretches are equal when they are the same class with
the same parameters; ``==`` and ``!=`` against another stretch type or ``None``
give unequal rather than raising.
"""

import numpy as np
import pytest

import tests.context  # noqa: F401 -- adds src/ to sys.path

from wiser.raster import stretch as st

_BINS = np.array([1, 2, 3, 4])
_EDGES = np.linspace(0.0, 1.0, 5)

# name -> (build a stretch, build one with different parameters or None)
_KINDS = {
    "base": (st.StretchBase, None),
    "linear": (lambda: st.StretchLinear(0.1, 0.9), lambda: st.StretchLinear(0.2, 0.9)),
    "equalize": (
        lambda: st.StretchHistEqualize(_BINS, _EDGES),
        lambda: st.StretchHistEqualize(_BINS[::-1], _EDGES),
    ),
    "sqrt": (st.StretchSquareRoot, None),
    "log2": (st.StretchLog2, None),
    "decorrelation": (st.StretchDecorrelation, None),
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
    assert a != b and not (a == b)
    assert b != a and not (b == a)
