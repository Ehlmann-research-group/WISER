"""
Each ROI submenu of the main view's context menu acts on the ROI it is titled with,
and each "selection N" item on selection N, when one right-click picks several; and
a right-click on a polygon ROI lists only the ROIs whose pixels include the click.
"""

from unittest import mock

import tests.context  # noqa: F401

import numpy as np
import pytest
from PySide6.QtCore import QPoint
from PySide6.QtGui import QContextMenuEvent
from PySide6.QtWidgets import QMenu

from test_utils.test_model import WiserTestModel
from wiser.raster.roi import RegionOfInterest
from wiser.raster.selection import PolygonSelection, RectangleSelection

pytestmark = [pytest.mark.functional]

ROI_HANDLERS = (
    "_on_edit_roi_info",
    "_on_show_roi_avg_spectrum",
    "_on_make_roi_into_mask",
    "_on_export_region_of_interest",
    "_on_export_roi_pixel_spectra",
    "_on_edit_roi_selection_geometry",
    "_on_delete_roi_selection_geometry",
    "_on_delete_roi",
)


@pytest.fixture
def test_model():
    model = WiserTestModel(use_gui=False)
    model.load_dataset(np.ones((3, 20, 20), dtype=np.float32))
    yield model
    model.close_app()


def _add_roi(test_model, name, *rects):
    roi = RegionOfInterest(name=name)
    for top_left, bottom_right in rects:
        roi.add_selection(RectangleSelection(QPoint(*top_left), QPoint(*bottom_right)))
    test_model.app_state.add_roi(roi)
    return roi


def _roi_submenu_actions(test_model, raster_xy):
    """Right-clicks raster_xy at full zoom; returns {ROI submenu title: its actions}."""
    pane = test_model.main_view
    pos = QPoint(*raster_xy)
    pane._onRasterContextMenu(
        test_model.get_main_view_rv((0, 0)),
        QContextMenuEvent(QContextMenuEvent.Mouse, pos, pos),
        testing=True,
    )
    names = {roi.get_name() for roi in test_model.app_state.get_rois()}
    return {m.title(): m.actions() for m in pane._menu.findChildren(QMenu) if m.title() in names}


def _trigger(test_model, actions):
    handlers = {name: mock.MagicMock() for name in ROI_HANDLERS}
    with mock.patch.multiple(test_model.main_view, **handlers):
        for action in actions:
            action.trigger()
    return handlers


def test_every_roi_submenu_acts_on_its_own_roi(test_model):
    ice = _add_roi(test_model, "ice", ((2, 2), (8, 8)))
    plateau = _add_roi(test_model, "plateau", ((5, 5), (12, 12)))
    submenus = _roi_submenu_actions(test_model, (6, 6))
    assert list(submenus) == ["ice", "plateau"]

    for roi in (ice, plateau):
        actions = [a for a in submenus[roi.get_name()] if a.text()]
        for name, handler in _trigger(test_model, actions).items():
            assert handler.call_count == 1, (roi.get_name(), name)
            assert handler.call_args.kwargs["roi"] is roi, (roi.get_name(), name)


def test_selection_items_act_on_their_own_selection(test_model):
    _add_roi(test_model, "ice", ((2, 2), (8, 8)), ((5, 5), (12, 12)))
    actions = {a.text(): a for a in _roi_submenu_actions(test_model, (6, 6))["ice"]}

    for sel_index in (0, 1):
        edit = _trigger(test_model, [actions[f"Edit selection {sel_index} geometry"]])
        assert edit["_on_edit_roi_selection_geometry"].call_args.kwargs["sel_index"] == sel_index
        delete = _trigger(test_model, [actions[f"Delete selection {sel_index} from ROI..."]])
        assert delete["_on_delete_roi_selection_geometry"].call_args.kwargs["sel_index"] == sel_index


def test_adjacent_polygons_are_picked_by_their_pixels_not_their_bounding_boxes(test_model):
    # Two triangles splitting one square along its diagonal: both bounding boxes are
    # the whole square, so bounding-box picking listed both wherever you clicked.
    for name, corners in (
        ("upper", [(2, 2), (16, 2), (2, 16)]),
        ("lower", [(16, 2), (16, 16), (2, 16)]),
    ):
        roi = RegionOfInterest(name=name)
        roi.add_selection(PolygonSelection([QPoint(*c) for c in corners]))
        test_model.app_state.add_roi(roi)

    assert list(_roi_submenu_actions(test_model, (4, 4))) == ["upper"]
    assert list(_roi_submenu_actions(test_model, (14, 14))) == ["lower"]
