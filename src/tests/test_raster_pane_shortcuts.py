"""Tests for the keyboard shortcuts of the main window and its raster panes.

Ctrl+Plus or Ctrl+Equal and Ctrl+Minus (Cmd on macOS) zoom the raster pane that
has keyboard focus, and "Add new Region of Interest" is Ctrl+Shift+R.  No two actions that
can be active at the same time may share a key sequence, since Qt treats such
a key press as ambiguous and triggers neither action.
"""

import itertools
import unittest

import tests.context

from test_utils.test_model import WiserTestModel

import numpy as np

import pytest

from PySide6.QtCore import Qt
from PySide6.QtGui import QAction, QKeySequence
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication, QWidget

pytestmark = [
    pytest.mark.smoke,
]


def _make_dataset():
    rows, cols, channels = 400, 400, 3
    row_values = np.linspace(0, 1, rows).reshape(rows, 1)
    impl = np.tile(row_values, (1, cols))
    return np.repeat(impl[np.newaxis, :, :], channels, axis=0)


def _owner_widgets(action: QAction):
    return [w for w in action.associatedObjects() if isinstance(w, QWidget)]


def _contains(outer: QWidget, inner: QWidget) -> bool:
    return outer is inner or outer.isAncestorOf(inner)


def _can_be_active_together(a: QAction, b: QAction) -> bool:
    """
    Whether some focus widget activates both actions' shortcuts.  Widget and
    widget-with-children contexts are both treated as covering the owner
    widget's children, which can only over-report a conflict.
    """
    contexts = (a.shortcutContext(), b.shortcutContext())
    if Qt.ApplicationShortcut in contexts:
        return True

    owners_a = _owner_widgets(a)
    owners_b = _owner_widgets(b)
    if Qt.WindowShortcut in contexts:
        return any(wa.window() is wb.window() for wa in owners_a for wb in owners_b)

    return any(_contains(wa, wb) or _contains(wb, wa) for wa in owners_a for wb in owners_b)


class TestRasterPaneShortcuts(unittest.TestCase):
    def setUp(self):
        self.test_model = WiserTestModel()
        dataset = self.test_model.load_dataset(_make_dataset())
        self.main_window = self.test_model.main_window
        self.main_view = self.test_model.main_view
        self.zoom_pane = self.test_model.zoom_pane
        self.zoom_pane.parentWidget().show()
        self.test_model.set_zoom_pane_dataset(dataset.get_id())

    def tearDown(self):
        self.test_model.close_app()
        del self.test_model

    def test_no_two_active_actions_share_a_shortcut(self):
        actions = [act for act in self.main_window.findChildren(QAction) if act.shortcuts()]
        self.assertTrue(actions)

        conflicts = []
        for a, b in itertools.combinations(actions, 2):
            shared = {k.toString() for k in a.shortcuts()} & {k.toString() for k in b.shortcuts()}
            if shared and _can_be_active_together(a, b):
                conflicts.append((sorted(shared), a.text(), b.text()))

        self.assertEqual(conflicts, [])

    def test_add_roi_shortcut(self):
        expected = QKeySequence("Ctrl+Shift+R")
        for pane in (self.main_view, self.zoom_pane):
            self.assertEqual(pane._act_create_roi.shortcuts(), [expected])

    def _zoom_with_key(self, focused_pane, other_pane, key):
        # The offscreen platform never activates a window, and Qt only
        # delivers shortcuts to the active window.
        QApplication.setActiveWindow(self.main_window)
        widget = focused_pane.get_rasterview()._image_widget
        widget.setFocus(Qt.OtherFocusReason)
        self.test_model.app.processEvents()
        self.assertTrue(widget.hasFocus())

        focused_scale = focused_pane.get_scale()
        other_scale = other_pane.get_scale()

        QTest.keyClick(widget, key, Qt.ControlModifier)
        self.test_model.app.processEvents()

        self.assertEqual(other_pane.get_scale(), other_scale)
        return focused_scale, focused_pane.get_scale()

    def test_ctrl_plus_zooms_in_focused_main_view_only(self):
        before, after = self._zoom_with_key(self.main_view, self.zoom_pane, Qt.Key_Plus)
        self.assertGreater(after, before)

    def test_ctrl_minus_zooms_out_focused_main_view_only(self):
        before, after = self._zoom_with_key(self.main_view, self.zoom_pane, Qt.Key_Minus)
        self.assertLess(after, before)

    def test_ctrl_plus_zooms_in_focused_zoom_pane_only(self):
        before, after = self._zoom_with_key(self.zoom_pane, self.main_view, Qt.Key_Plus)
        self.assertGreater(after, before)

    def test_ctrl_equal_zooms_in_focused_main_view_only(self):
        before, after = self._zoom_with_key(self.main_view, self.zoom_pane, Qt.Key_Equal)
        self.assertGreater(after, before)

    def test_ctrl_equal_zooms_in_focused_zoom_pane_only(self):
        before, after = self._zoom_with_key(self.zoom_pane, self.main_view, Qt.Key_Equal)
        self.assertGreater(after, before)

    def test_ctrl_minus_zooms_out_focused_zoom_pane_only(self):
        before, after = self._zoom_with_key(self.zoom_pane, self.main_view, Qt.Key_Minus)
        self.assertLess(after, before)


if __name__ == "__main__":
    unittest.main()
