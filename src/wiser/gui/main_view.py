import logging
import os
import traceback
from typing import Any, Union, Dict, List, Optional, Tuple

from PySide6.QtCore import *
from PySide6.QtGui import *
from PySide6.QtWidgets import *

import wiser.gui.generated.resources

from .export_image import ExportImageDialog
from .kmeans import KMeansDialog
from .linear_unmixing import LinearUnmixingDialog
from .mnf import MinimumNoiseFractionDialog
from .mtmf import MTMFDialog
from .permanent_plugins.pca_plugin import PCAPlugin
from .plugin_utils import add_plugin_context_menu_items
from .rasterpane import RasterPane
from .rasterview import RasterView, linked_scale_ratio, reference_point_to_target_point_rasterview
from .render_progress import render_progress
from .sav_golay import SavGolayDialog
from .scatter_plot_2D import ScatterPlot2DDialog
from .smooth_filter import SmoothingFilterDialog, SmoothingFilterKind
from .split_pane_dialog import SplitPaneDialog
from .stretch_builder import StretchBuilderDialog
from . import theme
from .toolbarmenu import ToolbarMenu
from .util import add_toolbar_action, get_painter

from .spectral_angle_mapper_tool import SAMTool
from .spectral_feature_fitting_tool import SFFTool

from wiser import plugins

from wiser.raster import roi_export

from wiser.raster.dataset import GeographicLinkState

from wiser.bandmath.types import VariableType


logger = logging.getLogger(__name__)

# Qt's maximum widget width and height (QWIDGETSIZE_MAX), in pixels.
QWIDGETSIZE_MAX = 16777215


class MainViewWidget(RasterPane):
    """
    This widget provides the main raster-data view in the user interface.
    """

    def __init__(self, app_state, parent=None):
        super().__init__(
            app_state=app_state,
            parent=parent,
            embed_toolbar=False,
            max_zoom_scale=16,
            zoom_options=[0.25, 0.5, 0.75, 1, 2, 4, 8, 16],
        )
        self._stretch_builder = StretchBuilderDialog(parent=self, app_state=app_state)
        self._export_image = ExportImageDialog(parent=self)

        # The (bands, colormap) a panel shows a dataset with in place of the
        # pane's, keyed by (panel position, dataset ID), and the stretch a panel
        # shows a band with in place of the application state's, keyed by
        # (panel position, dataset ID, band).  Kept for the session only;
        # projects do not save them.
        self._panel_display_overrides: Dict[Tuple[Tuple[int, int], int], Tuple[Tuple, Optional[str]]] = {}
        self._panel_stretch_overrides: Dict[Tuple[Tuple[int, int], int, int], Any] = {}

        # The panel position, dataset ID and display bands the stretch builder
        # was last shown for, and that panel's own stretches for the dataset at
        # that time.
        self._stretch_builder_panel: Optional[Tuple[Tuple[int, int], int, Tuple]] = None
        self._stretch_builder_saved_own: Dict[Tuple[Tuple[int, int], int, int], Any] = {}
        self._stretch_builder.stretch_changed.connect(self._on_builder_stretch_changed)
        self._stretch_builder.rejected.connect(self._on_builder_rejected)
        self._app_state.stretch_change_cancelled.connect(self._on_stretch_change_cancelled)

        self._link_view_scrolling = False
        self._link_view_state = GeographicLinkState.NO_LINK

        if self._app_state.get_config("feature-flags.linked-multi-view", default=True, as_type=bool):
            self._set_link_views_button_state()

        self._set_dataset_tools_button_state()

        self._interactive_scatter_highlight_points: List[Tuple[int, int]] = []
        self._interactive_scatter_render_ds_id: int = -1
        self._interactive_scatter_color: QColor = QColor(255, 0, 0)

    def _init_toolbar(self):
        """
        The main view initializes dataset tools, view tools, zoom tools, and
        selection tools.
        """
        self._init_dataset_tools()

        if self._app_state.get_config("feature-flags.linked-multi-view", default=True, as_type=bool):
            self._toolbar.addSeparator()
            self._init_view_tools()

        self._toolbar.addSeparator()
        self._init_zoom_tools()
        self._toolbar.addSeparator()
        self._init_select_tools()

    def _init_dataset_tools(self):
        """
        Override the default dataset-tools function to add a stretch-builder
        button to the dataset-tools part of the toolbar.
        """
        super()._init_dataset_tools()

        self._act_stretch_builder = add_toolbar_action(
            self._toolbar,
            ":/icons/stretch-builder.svg",
            self.tr("Stretch builder"),
            self,
        )
        self._act_stretch_builder.triggered.connect(self._on_stretch_builder)

    def _init_view_tools(self):
        """
        Initialize view management tools.  This subclass has the ability to show
        multiple sub-views, each with its own zoom level, and possibly with
        linked scrolling and zooming.
        """

        # The split-views chooser is a drop down menu of options the user can
        # choose from.  First populate the menu, then create the chooser button.

        chooser_items = [
            (self.tr("1 row x 1 column"), (1, 1)),
            (self.tr("1 row x 2 columns"), (1, 2)),
            (self.tr("2 rows x 1 column"), (2, 1)),
            (self.tr("2 rows x 2 columns"), (2, 2)),
            (self.tr("Other layout..."), (-1, -1)),
        ]
        self._view_chooser = ToolbarMenu(icon=theme.get_icon(":/icons/split-view.svg"), items=chooser_items)
        self._view_chooser.setToolTip(self.tr("Split/unsplit the main view"))
        self._toolbar.addWidget(self._view_chooser)
        self._view_chooser.triggered.connect(self._on_split_views)

        self._act_link_view_scroll = add_toolbar_action(
            self._toolbar,
            ":/icons/link-scroll.svg",
            self.tr("Link view scrolling"),
            self,
        )
        self._act_link_view_scroll.setCheckable(True)
        self._act_link_view_scroll.triggered.connect(self._on_link_view_scroll)

    def _init_zoom_tools(self):
        """
        Initialize zoom toolbar buttons.  This subclass adds a few extra zoom
        buttons to the zoom tools.
        """
        super()._init_zoom_tools()

        # Zoom to Actual Size
        self._act_zoom_to_actual = add_toolbar_action(
            self._toolbar,
            ":/icons/zoom-to-actual.svg",
            self.tr("Zoom to actual size"),
            self,
            before=self._act_cbox_zoom,
        )
        self._act_zoom_to_actual.triggered.connect(self._on_zoom_to_actual)

        # Zoom to Fit
        self._act_zoom_to_fit = add_toolbar_action(
            self._toolbar,
            ":/icons/zoom-to-fit.svg",
            self.tr("Zoom to fit"),
            self,
            before=self._act_cbox_zoom,
        )
        self._act_zoom_to_fit.triggered.connect(self._on_zoom_to_fit)

    def _context_menu_add_global_items(self, menu, rasterview):
        """
        This helper function adds "global" items to the context menu, that is,
        items that aren't specific to the location clicked in the window.
        """

        # When listening for these actions, pass in the rasterview that
        # generated the event.

        # Import and export ROIs

        act = menu.addAction(self.tr("Import ROIs..."))
        act.triggered.connect(
            lambda checked=False, rv=rasterview, **kwargs: self._on_import_regions_of_interest(rv)
        )

        act = menu.addAction(self.tr("Export all ROIs..."))
        act.triggered.connect(
            lambda checked=False, rv=rasterview, **kwargs: self._on_export_regions_of_interest(rv)
        )

        menu.addSeparator()

        # Submenu for RGB image export

        submenu = menu.addMenu(self.tr("Export RGB image"))

        act = submenu.addAction(self.tr("Export visible image area to RGB image..."))
        act.triggered.connect(
            lambda checked=False, rv=rasterview, **kwargs: self._on_export_image_visible_area(rv)
        )

        act = submenu.addAction(self.tr("Export full image extent to RGB image..."))
        act.triggered.connect(lambda checked=False, rv=rasterview, **kwargs: self._on_export_image_full(rv))

        submenu = menu.addMenu(self.tr("Data Analysis"))
        act = submenu.addAction(self.tr("Interactive Scatter Plot"))
        act.triggered.connect(lambda checked=False, rv=rasterview, **kwargs: self.on_scatter_plot_2D(rv))

        act = submenu.addAction(self.tr("Spectral Angle Mapper"))
        act.triggered.connect(
            lambda checked=False, rv=rasterview, **kwargs: self._on_open_spectral_angle_mapper(rv)
        )

        act = submenu.addAction(self.tr("Spectral Feature Fitting"))
        act.triggered.connect(
            lambda checked=False, rv=rasterview, **kwargs: self._open_spectral_feature_fitting(rv)
        )

        act = submenu.addAction(self.tr("Minimum Noise Fraction"))
        act.triggered.connect(lambda checked=False, rv=rasterview, **kwargs: self._open_mnf_dialog(rv))

        act = submenu.addAction(self.tr("Mixture Tuned Matched Filter"))
        act.triggered.connect(lambda checked=False, rv=rasterview, **kwargs: self._open_mtmf_dialog(rv))

        act = submenu.addAction(self.tr("Principal Component Analysis"))
        act.triggered.connect(lambda checked=False, rv=rasterview, **kwargs: self._open_pca_dialog(rv))

        act = submenu.addAction(self.tr("Linear Unmixing"))
        act.triggered.connect(
            lambda checked=False, rv=rasterview, **kwargs: self._open_linear_unmixing_dialog(rv)
        )

        act = submenu.addAction(self.tr("K-means"))
        act.triggered.connect(lambda checked=False, rv=rasterview, **kwargs: self._open_kmeans_dialog(rv))

        submenu = menu.addMenu(self.tr("Filters"))

        act = submenu.addAction(self.tr("Savitzky-Golay Filter..."))
        act.triggered.connect(lambda checked=False, rv=rasterview: self._open_savgol_dialog(rv))

        submenu.addSeparator()

        act = submenu.addAction(self.tr("Mean Smoothing Filter..."))
        act.triggered.connect(
            lambda checked=False, rv=rasterview: self._open_smoothing_filter_dialog(
                rv, SmoothingFilterKind.MEAN
            )
        )

        act = submenu.addAction(self.tr("Median Smoothing Filter..."))
        act.triggered.connect(
            lambda checked=False, rv=rasterview: self._open_smoothing_filter_dialog(
                rv, SmoothingFilterKind.MEDIAN
            )
        )

        act = submenu.addAction(self.tr("Gaussian Smoothing Filter..."))
        act.triggered.connect(
            lambda checked=False, rv=rasterview: self._open_smoothing_filter_dialog(
                rv, SmoothingFilterKind.GAUSSIAN
            )
        )

        # Plugin context-menus
        add_plugin_context_menu_items(
            self._app_state,
            self._app_services,
            plugins.ContextMenuType.RASTER_VIEW,
            menu,
            dataset=rasterview.get_raster_data(),
            display_bands=rasterview.get_display_bands(),
        )

    def _context_menu_add_end_items(self, menu, rasterview):
        """
        This helper function adds items to the context menu that should be at
        the end of the menu.
        """

        if not menu.isEmpty():
            menu.addSeparator()

        # act = menu.addAction('Save')

        act = menu.addAction("Edit dataset...")
        act.triggered.connect(lambda checked=False, rv=rasterview: self._on_edit_dataset(rv))

        act = menu.addAction("Save as...")
        act.triggered.connect(lambda checked=False, rv=rasterview: self._on_save_dataset_as(rv))

        act = menu.addAction("Close dataset")
        act.triggered.connect(lambda checked=False, rv=rasterview: self._on_close_dataset(rv))

    def _set_link_views_button_state(self):
        """
        Sets the enabled/disabled state of the "link view scrolling" button.
        """
        self._act_link_view_scroll.setEnabled(self._num_views != (1, 1))

    def _set_dataset_tools_button_state(self):
        """
        Sets the enabled/disabled state of the "stretch builder" button.
        """

        enabled = self._app_state.num_datasets() > 0 and self._num_views == (1, 1)

        self._dataset_chooser.setEnabled(enabled)
        self._act_band_chooser.setEnabled(enabled)
        self._act_stretch_builder.setEnabled(enabled)

    def _on_dataset_added(self, ds_id, view_dataset: bool = True):
        """
        Override the base-class implementation so we can also update the
        stretch-builder button state.
        """
        super()._on_dataset_added(ds_id, view_dataset)
        self._set_dataset_tools_button_state()

    def _on_dataset_removed(self, ds_id):
        """
        Override the base-class implementation to also drop the panels' own
        display settings for the dataset.
        """
        self._drop_panel_overrides(lambda pos, key_ds_id: key_ds_id == ds_id)
        super()._on_dataset_removed(ds_id)

    def _panel_display(self, pos: Tuple[int, int], ds_id: int) -> Optional[Tuple[Tuple, Optional[str]]]:
        return self._panel_display_overrides.get((pos, ds_id))

    def _set_local_display_bands(
        self, pos: Tuple[int, int], ds_id: int, bands: Tuple, colormap: Optional[str]
    ):
        """
        Give the panel at ``pos`` its own bands and colormap for dataset
        ``ds_id``; the other panels, the Context pane and the Zoom pane keep
        theirs.
        """
        bands = tuple(bands)
        self._panel_display_overrides[(pos, ds_id)] = (bands, colormap)
        stretches = self._panel_stretches(pos, ds_id, bands)
        self._rasterviews[pos].set_display_bands(bands, stretches=stretches, colormap=colormap)

    def _join_pane_display(self, pos: Tuple[int, int], ds_id: int):
        self._panel_display_overrides.pop((pos, ds_id), None)

    def _drop_panel_overrides(self, matches):
        """
        Drop the panels' own display settings whose ``(position, dataset ID)``
        satisfies ``matches(pos, ds_id)``.
        """
        for overrides in (self._panel_display_overrides, self._panel_stretch_overrides):
            for key in [k for k in overrides if matches(*k[:2])]:
                del overrides[key]

    def _panel_stretches(self, pos: Tuple[int, int], ds_id: int, bands: Tuple) -> List:
        shared = self._app_state.get_stretches(ds_id, bands)
        return [self._panel_stretch_overrides.get((pos, ds_id, b), s) for b, s in zip(bands, shared)]

    def _on_stretch_builder(self, checked=False, rasterview_pos=(0, 0)):
        """
        Show the Stretch Builder for the panel at ``rasterview_pos``, with its
        "apply to every pane" option ticked unless the panel has its own
        stretch for a band it shows.
        """
        rasterview = self.get_rasterview(rasterview_pos)
        dataset = rasterview.get_raster_data()
        ds_id = dataset.get_id()
        bands = rasterview.get_display_bands()
        self._stretch_builder_panel = (rasterview_pos, ds_id, tuple(bands))
        self._stretch_builder_saved_own = {
            k: v for k, v in self._panel_stretch_overrides.items() if k[:2] == (rasterview_pos, ds_id)
        }
        has_own = any((rasterview_pos, ds_id, b) in self._panel_stretch_overrides for b in bands)
        self._stretch_builder.show(dataset, bands, rasterview.get_stretches(), apply_globally=not has_own)

    def _on_builder_stretch_changed(self, ds_id: int, bands: Tuple, stretches: List, apply_globally: bool):
        """
        Apply a Stretch Builder change.  Applied globally, the change goes to
        the application state, and the panel the builder was shown for drops
        its own stretches for ``bands``.  Otherwise it becomes that panel's own
        stretches, and only that panel re-renders.  A cancelled render puts
        back the panel's own stretches and reloads the builder from what the
        panel shows.
        """
        pos = self._stretch_builder_panel[0]
        keys = [(pos, ds_id, b) for b in bands]
        own = self._panel_stretch_overrides
        previous = {k: own.pop(k) for k in keys if k in own}

        with render_progress(self.tr("Applying contrast stretch..."), cancellable=True) as progress:
            if apply_globally:
                self._app_state.set_stretches(ds_id, bands, stretches)
            else:
                self._panel_stretch_overrides.update(zip(keys, stretches))
                self._render_panel_stretches(pos, ds_id)

        if progress.was_cancelled():
            for key in keys:
                self._panel_stretch_overrides.pop(key, None)
            self._panel_stretch_overrides.update(previous)
            if previous or not apply_globally:
                self._stretch_builder.reload_stretches(self._panel_stretches(pos, ds_id, bands))

    def _on_builder_rejected(self):
        """
        Put back the own stretches the panel had when the Stretch Builder was
        shown; ``StretchBuilderDialog.reject`` has already restored the shared
        ones.
        """
        pos, ds_id, _ = self._stretch_builder_panel
        for key in [k for k in self._panel_stretch_overrides if k[:2] == (pos, ds_id)]:
            del self._panel_stretch_overrides[key]
        self._panel_stretch_overrides.update(self._stretch_builder_saved_own)
        with render_progress(self.tr("Applying contrast stretch..."), cancellable=False):
            self._render_panel_stretches(pos, ds_id)

    def _on_stretch_change_cancelled(self, ds_id: int, bands: Tuple):
        """
        After a cancelled stretch change for the dataset and bands the Stretch
        Builder is showing, reload its controls from what its panel shows.  The
        reload emits no ``stretch_changed``.
        """
        if not self._stretch_builder.isVisible():
            return
        pos, builder_ds_id, builder_bands = self._stretch_builder_panel
        if ds_id != builder_ds_id or tuple(bands) != builder_bands:
            return
        self._stretch_builder.reload_stretches(self._panel_stretches(pos, ds_id, bands))

    def _render_panel_stretches(self, pos: Tuple[int, int], ds_id: int):
        """Re-render the panel at ``pos`` with its stretches, if it still shows dataset ``ds_id``."""
        rv = self._rasterviews.get(pos)
        if rv is None or rv.get_raster_data() is None or rv.get_raster_data().get_id() != ds_id:
            return
        stretches = self._panel_stretches(pos, ds_id, rv.get_display_bands())
        if all(new is old for new, old in zip(stretches, rv.get_stretches())):
            return
        rv.set_stretches(stretches)

    def _on_import_regions_of_interest(self, rasterview):
        """
        Imports ROIs from a GeoJSON file onto the dataset ``rasterview`` shows.
        No ROI is created, and the user is told why, when the raster-view
        shows no dataset or the file cannot be mapped onto the dataset.
        """
        dataset = rasterview.get_raster_data()
        if dataset is None:
            QMessageBox.warning(
                self,
                self.tr("Cannot Import ROIs"),
                self.tr("Show a dataset in the main view to import ROIs onto it."),
            )
            return

        selected = QFileDialog.getOpenFileName(
            self,
            self.tr("Import Regions of Interest"),
            self._app_state.get_current_dir(),
            self.tr("GeoJSON files (*.geojson);;All Files (*)"),
        )

        if selected[0]:
            try:
                rois = roi_export.import_geojson_file_to_rois(selected[0], dataset)
            except ValueError as e:
                QMessageBox.warning(self, self.tr("Cannot Import ROIs"), str(e))
                return
            for roi in rois:
                self._app_state.add_roi(roi, make_name_unique=True)

            self.roi_selection_changed.emit(None, None)

    def _on_export_regions_of_interest(self, rasterview):
        dataset = rasterview.get_raster_data()
        proceed, non_earth_crs = self._roi_export_non_earth_crs(dataset)
        if not proceed:
            return

        selected = QFileDialog.getSaveFileName(
            self,
            self.tr("Export All Regions of Interest"),
            self._app_state.get_current_dir(),
            self.tr("GeoJSON files (*.geojson);;All Files (*)"),
        )

        if selected[0]:
            all_rois = self._app_state.get_rois()
            # TODO(donnie):  Find all ROIs compatible with the rasterview's
            #     current data-set.
            roi_export.export_roi_list_to_geojson_file(
                all_rois, dataset, selected[0], non_earth_crs=non_earth_crs
            )

    def _on_export_image_visible_area(self, rasterview):
        visible = rasterview.get_visible_region()
        self._export_image.configure(
            rasterview,
            visible.x(),
            visible.y(),
            visible.width(),
            visible.height(),
            rasterview.get_scale(),
        )

        # The dialog will save the image to disk, if the user completes the
        # operation.
        self._export_image.exec()

    def _on_export_image_full(self, rasterview):
        dataset = rasterview.get_raster_data()
        self._export_image.configure(rasterview, 0, 0, dataset.get_width(), dataset.get_height(), 1.0)

        self._export_image.exec()

    def _on_edit_dataset(self, rasterview):
        """
        Edits the dataset in the rasterview.
        """
        dataset = rasterview.get_raster_data()
        dataset.show_edit_dataset_dialog(self._app_state._app)

    def _on_save_dataset_as(self, rasterview):
        dataset = rasterview.get_raster_data()
        # TODO(donnie):  Don't do it this way!
        self._app_state._app._on_save_dataset(dataset.get_id())

    def _on_close_dataset(self, rasterview):
        dataset = rasterview.get_raster_data()
        # TODO(donnie):  Don't do it this way!
        self._app_state._app._on_close_dataset(dataset.get_id())

    def _on_dataset_changed(self, act):
        super()._on_dataset_changed(act)
        self._app_state.mainview_dataset_changed.emit(self.get_rasterview().get_raster_data().get_id())

    def get_stretch_builder(self):
        return self._stretch_builder

    def _on_split_views(self, action):
        """
        This function handles when the user requests a split-view layout of some
        structure.
        """
        new_dim = action.data()

        if new_dim == (-1, -1):
            # User wants a general MxN layout.
            dialog = SplitPaneDialog(initial=self._num_views)
            if dialog.exec() != QDialog.Accepted:
                return

            new_dim = dialog.get_dimensions()

        if new_dim != self._num_views:
            msg = self.tr("Switching main view to {rows}x{cols} display")
            msg = msg.format(rows=new_dim[0], cols=new_dim[1])
            self._app_state.show_status_text(msg, 10)

        self._init_rasterviews(new_dim)
        self._drop_panel_overrides(lambda pos, ds_id: pos not in self._rasterviews)
        # The Stretch Builder's panel may have left the layout; keep the changes
        # made so far and close it.
        if self._stretch_builder.isVisible() and self._stretch_builder_panel[0] not in self._rasterviews:
            self._stretch_builder.accept()

        self._set_dataset_tools_button_state()
        self._set_link_views_button_state()

    def _on_open_spectral_angle_mapper(self, rasterview):
        dlg = SAMTool(self._app_state, parent=self)
        dlg.setAttribute(Qt.WA_DeleteOnClose, True)
        dlg.show()

    def _open_spectral_feature_fitting(self, rasterview):
        dlg = SFFTool(self._app_state, parent=self)
        dlg.setAttribute(Qt.WA_DeleteOnClose, True)
        dlg.show()

    def _open_mnf_dialog(self, rasterview):
        dataset = rasterview.get_raster_data()
        dataset_id = None if dataset is None else dataset.get_id()
        app_services = self._app_services
        dlg = MinimumNoiseFractionDialog(self._app_state, app_services, parent=self)
        dlg.setAttribute(Qt.WA_DeleteOnClose, True)
        dlg.select_dataset(dataset_id)
        dlg.show()
        dlg.raise_()
        dlg.activateWindow()

    def _open_kmeans_dialog(self, rasterview):
        dataset = rasterview.get_raster_data()
        dataset_id = None if dataset is None else dataset.get_id()
        dlg = KMeansDialog(self._app_state, self._app_services, parent=self)
        dlg.select_dataset(dataset_id)
        dlg.show()
        dlg.raise_()
        dlg.activateWindow()

    def _open_mtmf_dialog(self, rasterview):
        dataset = rasterview.get_raster_data()
        dataset_id = None if dataset is None else dataset.get_id()
        self._mtmf_dialog = MTMFDialog(self._app_state, self._app_services, parent=self)
        self._mtmf_dialog.select_image_cube_dataset(dataset_id)
        self._mtmf_dialog.show()
        self._mtmf_dialog.raise_()
        self._mtmf_dialog.activateWindow()

    def _open_pca_dialog(self, rasterview):
        dataset = rasterview.get_raster_data()
        if dataset is None:
            return
        self._pca_plugin = PCAPlugin()
        self._pca_plugin.show_pca(
            context={
                "dataset": dataset,
                "wiser": self._app_state,
                "app_services": self._app_services,
            }
        )

    def _open_linear_unmixing_dialog(self, rasterview):
        dataset = rasterview.get_raster_data()
        dataset_id = None if dataset is None else dataset.get_id()
        if not hasattr(self, "_linear_unmixing_dialog") or self._linear_unmixing_dialog is None:
            self._linear_unmixing_dialog = LinearUnmixingDialog(
                self._app_state, self._app_services, parent=self
            )
        self._linear_unmixing_dialog.select_dataset(dataset_id)
        self._linear_unmixing_dialog.show()
        self._linear_unmixing_dialog.raise_()
        self._linear_unmixing_dialog.activateWindow()

    def on_scatter_plot_2D(self, rasterview=None, testing=False):
        # If dialog exists and is already visible, just bring it to front
        if (
            hasattr(self, "_interactive_scatter_plot_dialog")
            and self._interactive_scatter_plot_dialog is not None
            and self._interactive_scatter_plot_dialog.isVisible()
        ):
            self._interactive_scatter_plot_dialog.raise_()
            self._interactive_scatter_plot_dialog.activateWindow()
            return
        self._interactive_scatter_plot_dialog = ScatterPlot2DDialog(
            self._make_interactive_scatter_plot_highlights,
            self._clear_interactive_scatter_plot_highlights,
            self._app_state,
            testing=testing,
            parent=self,
        )
        self._interactive_scatter_plot_dialog.show()
        return self._interactive_scatter_plot_dialog

    def _make_interactive_scatter_plot_highlights(
        self, selected_points, render_ds_id, color_hex: Optional[str] = None
    ):
        # Highlight the selected points
        rows, cols, x_val, y_val = selected_points
        assert len(rows) == len(cols), "Returned pixel rows do not equal returned pixel columns."
        self._interactive_scatter_highlight_points = [(rows[i], cols[i]) for i in range(len(cols))]
        self._interactive_scatter_render_ds_id = render_ds_id
        if color_hex:
            try:
                self._interactive_scatter_color = QColor(color_hex)
            except Exception:
                self._interactive_scatter_color = QColor(255, 0, 0)
        self.update_all_rasterviews()

    def _clear_interactive_scatter_plot_highlights(self):
        self._interactive_scatter_highlight_points = []
        self._interactive_scatter_render_ds_id = -1
        self.update_all_rasterviews()

    def is_scrolling_linked(self):
        return self._link_view_scrolling

    def _views_linked(self) -> bool:
        return self._link_view_scrolling

    def on_rasterview_dataset_changed(self):
        """
        Currently, this function is used to change the dataset link state when
        a new dataset is showed to a raster view. If the displayed datasets can
        still be linked, the link state is updated for them; otherwise we stop
        linking.
        """
        # We only do something if link_view_scroll is true, if not we do nothing
        if self._link_view_scrolling:
            linkable, link_state = self._app_state.multiple_displayed_datasets_link_compatible()
            if linkable:
                self._link_view_state = link_state
                self.set_scale(self.get_scale())
                self._update_zoom_widgets()
            else:
                self._act_link_view_scroll.setChecked(False)
                self._link_view_scrolling = False

    def _on_link_view_scroll(self, checked):
        """
        This function handles when the user links or unlinks raster-view
        scrolling.  When raster-view scrolling is linked, every raster view
        takes the active raster view's scroll position and its scale, or the
        scale that shows the same ground for a spatial link (see set_scale()).
        """

        (
            linkable,
            link_type,
        ) = self._app_state.multiple_displayed_datasets_link_compatible()

        if checked and not linkable:
            # TODO(donnie):  Not sure if it's better to tell the user why the
            #     view scrolling can't be linked, or to disable it.  For now,
            #     we tell the user why it isn't possible.
            QMessageBox.information(
                self,
                self.tr("Cannot Link Views"),
                self.tr(
                    "Cannot link views unless multiple datasets\n"
                    + "are displayed, and each pair of them either\n"
                    + "overlaps geographically or, if either is\n"
                    + "not georeferenced, has the same dimensions."
                ),
            )

            self._act_link_view_scroll.setChecked(False)
            return

        # If we got here, we can link or unlink view scrolling.
        self._link_view_scrolling = checked
        self._link_view_state = link_type
        if checked:
            self._app_state.show_status_text(self.tr("Linked view scrolling is ON"), 5)

            # Match the scale and scroll state of all raster views to the
            # active raster view.
            self.set_scale(self.get_scale())
            self._update_zoom_widgets()
        else:
            self._app_state.show_status_text(self.tr("Linked view scrolling is OFF"), 5)
            # We want this to updatethe main view raster view's highlight box, so the linked
            # highlight boxes go away when we stop linking
            for rv in self._rasterviews.values():
                rv.update()
        # Panes that follow the link button redraw their highlights.
        self.viewport_change.emit(self._get_rasterview_position(self.get_active_rasterview()))

    def _afterRasterPaint(self, rasterview, widget, paint_event):
        super()._afterRasterPaint(rasterview, widget, paint_event)

        self._draw_interactive_scatter_plot_highlights(rasterview, widget, paint_event)

    def _draw_interactive_scatter_plot_highlights(self, rasterview: RasterView, widget, paint_event):
        rasterview_ds = rasterview.get_raster_data()
        if rasterview_ds is None:
            return
        rasterview_ds_id = rasterview_ds.get_id()
        if rasterview_ds_id != self._interactive_scatter_render_ds_id:
            return
        if self._interactive_scatter_highlight_points:
            with get_painter(widget) as painter:
                painter.setPen(QPen(self._interactive_scatter_color, 2))

                scale = rasterview.get_scale()

                for row, col in self._interactive_scatter_highlight_points:
                    # Convert dataset coordinates to screen coordinates
                    # Add 0.5 to center the point within the pixel
                    screen_x = (col + 0.5) * scale
                    screen_y = (row + 0.5) * scale

                    painter.drawPoint(screen_x, screen_y)

    def _afterRasterScroll(self, rasterview, dx, dy, propagate_scroll):
        """
        This function is called when the raster-view's scrollbars are moved.

        It fires an event that the visible region of the raster-view has
        changed.

        If multiple raster-views are active, and scrolling is linked, this also
        propagates the scroll changes to the other raster-views.
        """
        # Invoke the superclass version of this operation to emit the
        # viewport-changed event.
        super()._afterRasterScroll(rasterview, dx, dy, propagate_scroll)
        if propagate_scroll:
            self._sync_scroll_state(rasterview)

    def _sync_scroll_state(self, rasterview: RasterView) -> None:
        """
        This helper function synchronizes the scroll state of all raster views
        in this pane.  The source rasterview to take the scroll state from is
        specified as the argument.
        """
        sb_state = rasterview.get_scrollbar_state()
        center_screen = rasterview.get_visible_region_center()
        if sb_state is None or center_screen is None:
            return
        link_state = self._link_view_state
        if len(self._rasterviews) > 1 and self._link_view_scrolling:
            for rv in self._rasterviews.values():
                # Skip the rasterview that generated the scroll event
                if rv is rasterview:
                    continue

                # Even if we do not have to move the rv to make the point visible or scroll
                # we will want to update the raster view so the highlight box gets updated
                rv.update()
                # If we are linkinging by pixel, we simply do so
                if link_state == GeographicLinkState.PIXEL:
                    rv.set_scrollbar_state(sb_state)
                # Now we are linking by spatial reference system
                elif link_state == GeographicLinkState.SPATIAL:
                    ds = rv.get_raster_data()
                    if ds is None:
                        continue

                    x = center_screen[0]
                    y = center_screen[1]
                    rv.make_point_visible(x, y, margin=0.5, reference_rasterview=rasterview)

                else:
                    raise ValueError(f"Geographic link state is incorrect: {link_state}")

    def set_scale(self, scale: float) -> None:
        """
        Sets the zoom scale of the active raster-view (see
        get_active_rasterview()).  With linked views and more than one
        raster-view, every other raster-view with data is scaled to show the
        same ground extent:  ``scale * linked_scale_ratio(active, other)``, the
        same scale for a pixel link.  Raster-views without data are skipped.
        The followers' scales are not limited by the pane's maximum zoom.

        If a raster-view's scaled image would exceed Qt's maximum widget size
        (QWIDGETSIZE_MAX pixels), ``scale`` is reduced so the largest scaled
        image fits, and a status message reports it.

        Raises:
            ValueError: if a pair of displayed datasets cannot be linked (see
                linked_scale_ratio()).
        """
        active = self.get_active_rasterview()
        if not (self._link_view_scrolling and self.is_multi_view()) or active.get_raster_data() is None:
            active.scale_image(scale)
            return

        ratios = [(active, 1.0)] + [
            (rv, linked_scale_ratio(active, rv))
            for rv in self._rasterviews.values()
            if rv is not active and rv.get_raster_data() is not None
        ]
        max_scale = min(
            QWIDGETSIZE_MAX
            / (ratio * max(rv.get_raster_data().get_width(), rv.get_raster_data().get_height()))
            for rv, ratio in ratios
        )
        if scale > max_scale:
            scale = max_scale
            self._app_state.show_status_text(
                self.tr(
                    "Zoom limited to {percent}% so linked views stay within the maximum image size"
                ).format(percent=int(scale * 100)),
                10,
            )

        for rv, ratio in ratios:
            rv.scale_image(scale * ratio)
        self._sync_scroll_state(active)

    def make_reference_point_visible(self, x, y, reference_rasterview: RasterView) -> None:
        """
        Centers raster-views on pixel (x, y) of the dataset shown in
        ``reference_rasterview``, a raster-view outside this pane.

        With linked scrolling off, only raster-views showing that same dataset
        move.  With it on, the first raster-view whose dataset can be mapped
        from the reference dataset is centered on the centre of pixel (x, y)
        mapped into its dataset without rounding, and every other raster-view
        is centered on that point mapped into its own dataset.  Each
        raster-view is centered on the point itself rather than on the first
        raster-view's visible centre, which differs from the point when that
        view is scrolled against an edge.  If no raster-view can be
        mapped from the reference dataset, nothing moves.
        """
        reference_ds = reference_rasterview.get_raster_data()
        if not self._link_view_scrolling:
            for rv in self._rasterviews.values():
                if rv.get_raster_data() is reference_ds:
                    rv.make_point_visible(x + 0.5, y + 0.5)
            return

        for rv in self._rasterviews.values():
            target = reference_point_to_target_point_rasterview((x + 0.5, y + 0.5), reference_rasterview, rv)
            if target is not None:
                rv.make_point_visible(*target)
                for other in self._rasterviews.values():
                    if other is not rv:
                        other.update()
                        other.make_point_visible(*target, reference_rasterview=rv)
                return

    def set_viewport_highlight(
        self, viewport: Union[QRect, QRectF], rasterview: RasterView, scroll_to_viewport: bool = True
    ):
        """
        Sets the "viewport highlight" to be displayed in this raster-pane. This
        is used to allow the Main View to show the Zoom Pane viewport.

        This function always only takes in one viewport and one rasterview because
        the Zoom Pane only has one viewport and rasterview.

        If ``scroll_to_viewport`` is True, a raster-view whose visible area does
        not contain the viewport is scrolled to center it; if False, no
        raster-view scrolls.
        """
        dataset = rasterview.get_raster_data()
        if dataset is None:
            return

        self.create_viewport_highlight_dictionary(viewport, rasterview)

        # We only update all the rasterviews if we are linking them. If not then we
        # just update the passed in rasterview
        if self._link_view_scrolling:
            # If the specified viewport highlight region is not entirely within this
            # raster-view's visible area, scroll such that the viewport highlight is
            # in the middle of the raster-view's visible area.
            for rv in self._rasterviews.values():
                visible = rv.get_visible_region()
                if visible is None or viewport is None:
                    rv.update()
                    continue

                if scroll_to_viewport and not visible.contains(viewport):
                    center = QRectF(viewport).center()
                    rv.make_point_visible(center.x(), center.y(), reference_rasterview=rasterview)

                # Repaint raster-view
                rv.update()
        else:
            for rv in self._rasterviews.values():
                rv_dataset = rv.get_raster_data()
                visible = rv.get_visible_region()

                if rv_dataset is None or visible is None:
                    rv.update()
                    continue

                if viewport is None:
                    # The case when the zoom pane is not displaying anything. We just want
                    # to update the rasterview and move on
                    rv.update()
                    continue

                # We only want to change a rasterview if it has the same underlying dataset
                if rv_dataset == dataset:
                    if scroll_to_viewport and not visible.contains(viewport):
                        center = QRectF(viewport).center()
                        rv.make_point_visible(center.x(), center.y(), reference_rasterview=rasterview)

                # Repaint raster-view. We always repaint to account
                # for highlight boxes that may have been switched off
                rv.update()

    def _draw_viewport_highlight(self, rasterview, widget, paint_event):
        """
        This helper function draws the viewport highlight in this raster-pane.

        It mainly relies on the parent class's implementation.
        """
        if self._viewport_highlight is not None:
            assert (
                len(list(self._viewport_highlight.values())) == 1
            ), "self._viewport_highlight has more than 1 entry"
        super()._draw_viewport_highlight(rasterview, widget, paint_event)

    def _open_savgol_dialog(self, rasterview) -> None:
        dataset = rasterview.get_raster_data()
        if dataset is None:
            return
        target_id = dataset.get_id()
        if target_id is None:
            target_id = self._app_state.take_next_id()
            dataset.set_id(target_id)
        dlg = SavGolayDialog(
            app_state=self._app_state,
            app_services=self._app_services,
            target_type=VariableType.IMAGE_CUBE_DATASET,
            target_id=int(target_id),
            parent=self,
        )
        dlg.exec_()

    def _open_smoothing_filter_dialog(self, rasterview, filter_kind: SmoothingFilterKind) -> None:
        dataset = rasterview.get_raster_data()
        target_id = None if dataset is None else dataset.get_id()
        dlg = SmoothingFilterDialog(
            app_state=self._app_state,
            app_services=self._app_services,
            filter_kind=filter_kind,
            target_dataset_id=target_id,
            parent=self,
        )
        dlg.exec_()

    def _on_zoom_to_actual(self, evt):
        """Zoom the view to 100% scale."""

        self.set_scale(1.0)
        self._update_zoom_widgets()

    def _on_zoom_to_fit(self):
        """
        Zoom the active raster-view such that its entire image fits in the
        view; linked raster-views follow (see set_scale()).
        """
        rasterview = self.get_active_rasterview()
        rasterview.scale_image_to_fit()
        self.set_scale(rasterview.get_scale())

        self._update_zoom_widgets()

    def _on_zoom_in(self, evt):
        """Zoom in the active raster-view by one level."""
        super()._on_zoom_in(evt)
        self.viewport_change.emit(self._get_rasterview_position(self.get_active_rasterview()))

    def _on_zoom_out(self, evt):
        """Zoom out the active raster-view by one level."""
        super()._on_zoom_out(evt)
        self.viewport_change.emit(self._get_rasterview_position(self.get_active_rasterview()))
