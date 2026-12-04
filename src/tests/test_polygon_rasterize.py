"""Tests that rasterize_polygon covers the same pixels whatever the vertex order."""

import pytest

from wiser.raster.polygon import rasterize_polygon

pytestmark = [pytest.mark.unit]


def _pixels(points):
    return rasterize_polygon(points).get_set()


@pytest.mark.parametrize(
    "points",
    [
        [(2, 1), (0, 7), (8, 10)],
        [(15, 25), (25, 50), (45, 15), (30, 10)],
        [(10, 10), (10, 20), (20, 20), (20, 10)],
        [(3, 3), (12, 4), (9, 9), (6, 5), (2, 11)],
    ],
)
def test_pixels_do_not_depend_on_vertex_direction_or_start(points):
    expected = _pixels(points)
    for start in range(len(points)):
        rotated = points[start:] + points[:start]
        assert _pixels(rotated) == expected
        assert _pixels(rotated[::-1]) == expected


def test_triangle_drawn_in_either_direction_covers_the_same_pixels():
    clockwise = _pixels([(2, 1), (8, 10), (0, 7)])
    counter_clockwise = _pixels([(2, 1), (0, 7), (8, 10)])
    assert clockwise == counter_clockwise
    assert len(clockwise) == 40
