"""Tests for the export plot-image dialog's note about a missing legend (#487)."""

import unittest

import tests.context  # noqa: F401 -- adds src/ to sys.path

from matplotlib.backends.backend_qtagg import FigureCanvas
from matplotlib.figure import Figure
from PySide6.QtWidgets import QApplication

from wiser.gui.export_plot_image import ExportPlotImageDialog

import pytest

pytestmark = [
    pytest.mark.unit,
]


def _figure(with_legend):
    figure = Figure()
    FigureCanvas(figure)
    axes = figure.add_subplot()
    axes.plot([500, 600], [0.1, 0.2], label="spectrum A")
    axes.plot([500, 600], [0.3, 0.4], label="spectrum B")
    if with_legend:
        axes.legend()
    return figure


class TestExportPlotImageLegendNote(unittest.TestCase):
    def setUp(self):
        self.app = QApplication.instance() or QApplication([])

    def test_plot_without_legend_explains_how_to_add_one(self):
        dialog = ExportPlotImageDialog(_figure(with_legend=False))
        self.assertFalse(dialog._ui.lbl_no_legend.isHidden())
        self.assertIn("Legend:", dialog._ui.lbl_no_legend.text())

    def test_plot_with_legend_has_no_note(self):
        dialog = ExportPlotImageDialog(_figure(with_legend=True))
        self.assertTrue(dialog._ui.lbl_no_legend.isHidden())


if __name__ == "__main__":
    unittest.main()
