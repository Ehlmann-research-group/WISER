import logging
import platform
import pprint
import shutil
import sys
import tempfile
import traceback
import webbrowser
from functools import partial
from typing import Callable, List, Optional, Set, Tuple

from PySide6.QtGui import QKeySequence

from test_utils.test_event_loop_functions import TestingWidget
from wiser import bandmath
from wiser import plugins
from wiser.bandmath.utils import (
    TEMP_FOLDER_PATH,
    bandmath_success_callback,
    bandmath_progress_callback,
    bandmath_error_callback,
)
from wiser.config import FLAGS
from wiser.gui.app_services import AppServices
from wiser.gui.kmeans import KMeansDialog
from wiser.gui.linear_unmixing import LinearUnmixingDialog
from wiser.gui.mnf import MinimumNoiseFractionDialog
from wiser.gui.mtmf import MTMFDialog
from wiser.gui.permanent_plugins.continuum_removal_plugin import ContinuumRemovalPlugin
from wiser.gui.permanent_plugins.pca_plugin import PCAPlugin
from wiser.gui.sav_golay import SavGolayPlugin
from wiser.gui.spectral_angle_mapper_tool import SAMTool
from wiser.gui.spectral_feature_fitting_tool import SFFTool
from wiser.gui.subprocessing_manager import ProcessManager
from wiser.raster import RasterDataSet
from wiser.raster.data_cache import DataCache
from wiser.raster.dataset import GeographicLinkState, reference_pixel_to_target_pixel_ds
from wiser.raster.selection import SinglePixelSelection
from wiser.raster.spectral_library import ListSpectralLibrary
from wiser.raster.spectrum import (
    SpectrumAtPoint,
    SpectrumAverageMode,
)
from wiser.project.bundle import ProjectBundle
from wiser.project.migrate import ProjectTooNewError
from wiser.project.persisters.datasets import ProjectDatasetGridError
from wiser.project.orchestrate import (
    open_bundle,
    project_embeds_datasets,
    restore_bundle,
    save_project,
)
from wiser.project.save_plan import resolver_for_excluded
from wiser.utils.primitives import PriorityClass
from wiser.utils.task_stage_utils import get_save_external_dataset_pipeline
from wiser.utils.task_system import SemanticTask
from . import bug_reporting
from .about_dialog import AboutDialog
from .activity_monitor import ActivityMonitorDialog
from .activity_monitor_button import ActivityMonitorButton
from .app_config import ApplicationConfig, get_wiser_config_dir
from .app_config_dialog import AppConfigDialog
from .app_state import ApplicationState
from .update_check import RELEASES_PAGE, UpdateChecker
from .bandmath_dialog import BandMathDialog
from .context_pane import ContextPane
from .dockable import DockablePane
from .geo_reference_dialog import GeoReferencerDialog
from .image_coords_widget import ImageCoordsWidget
from .import_spectra_text import ImportSpectraTextDialog
from .infoview import DatasetInfoView
from .main_view import MainViewWidget
from .pixel_value_widget import PixelValueWidget
from .progress_task import run_with_progress
from .rasterpane import RecenterMode
from .reference_creator_dialog import ReferenceCreatorDialog
from .mosaic_dialog import SeamlessMosaicDialog
from .save_dataset import SaveDatasetDialog
from .save_project_dialog import SaveProjectDialog
from .similarity_transform_dialog import SimilarityTransformDialog
from .spectrum_plot import SpectrumPlot
from .util import *
from .zoom_pane import ZoomPane

logger = logging.getLogger(__name__)


# TODO(donnie):  We also need an "offline/local" location for the manual,
#     for when it's downloaded to the local system.
ONLINE_WISER_MANUAL_URL = "https://ehlmann-research-group.github.io/WISER-UserManual/"


class SaveDatasetSemanticTask(QObject, SemanticTask):
    save_completed = Signal(int)

    def __init__(
        self,
        app_state: ApplicationState,
        dataset: RasterDataSet,
        input_ref,
        path: str,
        format: str,
        config: dict,
    ):
        QObject.__init__(self)
        SemanticTask.__init__(
            self,
            priority_class=PriorityClass.BACKGROUND,
            input_ref=input_ref,
            algorithm_pipeline=get_save_external_dataset_pipeline(
                dataset_ref=input_ref,
                path=path,
                format=format,
                config=config,
            ),
            task_title="Save Dataset",
            task_variables={
                "Dataset": dataset.get_name(),
                "Path": path,
                "Format": format,
            },
        )
        self.id = app_state.take_next_id()
        self._app_state = app_state
        self._dataset_id = dataset.get_id()
        self.save_completed.connect(self._mark_dataset_clean)

    def completion_callback(self, bindings) -> None:
        _ = bindings
        if self._dataset_id is not None:
            self.save_completed.emit(int(self._dataset_id))

    @Slot(int)
    def _mark_dataset_clean(self, dataset_id: int) -> None:
        if self._app_state.has_dataset(dataset_id):
            self._app_state.get_dataset(dataset_id).set_dirty(False)


class DataVisualizerApp(QMainWindow):
    def __init__(
        self,
        config_path: Optional[str] = None,
        config: Optional[ApplicationConfig] = None,
    ):
        """
        Initialize the data-visualization app.  This method initializes the
        model, various views, and hooks them together with the controller code.
        """
        super().__init__(None)
        self.setWindowTitle(self.tr("Workbench for Imaging Spectroscopy Exploration and Research"))
        self.setWindowIcon(QIcon(":/icons/wiser.ico"))
        # Internal state

        if config_path is None:
            config_path = get_wiser_config_dir()

        self._config_path: str = config_path

        self._app_state: ApplicationState = ApplicationState(self, config=config)
        self._data_cache = DataCache()
        self._app_state.set_data_cache(self._data_cache)

        # Path of the project file the session was last saved to / opened from,
        # so "Save Project" re-saves in place.  ``None`` until a Save As / Open.
        # The selection and storage mode it was saved with are kept alongside it, so
        # saving in place reproduces the project the user chose rather than the whole
        # session -- and so the Save dialog reopens on that same selection.
        self._current_project_path: Optional[str] = None
        self._current_excluded: Set[Tuple[str, object]] = set()
        self._current_self_contained: bool = False
        self._project_extract_dir: Optional[str] = None

        # True while modified datasets are being saved ahead of a quit or a project
        # open, which then goes ahead only once every save has succeeded.  A cancelled
        # save holds it until its worker has stopped writing.
        self._saving_unsaved: bool = False

        self._activity_monitor: ActivityMonitorDialog = ActivityMonitorDialog(parent=self)
        self._activity_monitor_button: ActivityMonitorButton = ActivityMonitorButton(
            self._activity_monitor,
            parent=self,
        )

        # App Services

        self._app_services: AppServices = AppServices(self._activity_monitor, parent=self)

        # Application Toolbars

        self._init_menus()

        self._main_toolbar: QToolBar = self.addToolBar(self.tr("Main"))
        self._main_toolbar.setObjectName("main_toolbar")  # Needed for UI persistence
        self._init_toolbars()

        # Plugins

        self._init_plugins()

        # Status bar

        self.statusBar().addPermanentWidget(self._activity_monitor_button)

        self._pixel_value_widget = PixelValueWidget(self)
        self.statusBar().addPermanentWidget(self._pixel_value_widget)

        self._image_coords = ImageCoordsWidget(self)
        self.statusBar().addPermanentWidget(self._image_coords)

        self.statusBar().showMessage(
            self.tr("Welcome to WISER - the Workbench for Imaging Spectroscopy Exploration and Research"),
            10000,
        )

        # Context pane

        self._context_pane = ContextPane(
            self._app_state, main_view_linked=lambda: self._main_view.is_scrolling_linked()
        )
        self._make_dockable_pane(
            self._context_pane,
            name="context_pane",
            title=self.tr("Context"),
            icon=":/icons/context-pane.svg",
            tooltip=self.tr("Show/hide the context pane"),
            allowed_areas=Qt.LeftDockWidgetArea
            | Qt.RightDockWidgetArea
            | Qt.TopDockWidgetArea
            | Qt.BottomDockWidgetArea,
            area=Qt.LeftDockWidgetArea,
        )

        # Zoom pane

        self._zoom_pane = ZoomPane(
            self._app_state,
            main_view_scale=lambda: self._main_view.get_scale(),
            main_view_linked=lambda: self._main_view.is_scrolling_linked(),
        )
        dockable = self._make_dockable_pane(
            self._zoom_pane,
            name="zoom_pane",
            title=self.tr("Zoom"),
            icon=":/icons/zoom-pane.svg",
            tooltip=self.tr("Show/hide the zoom pane"),
            allowed_areas=Qt.LeftDockWidgetArea | Qt.RightDockWidgetArea,
            area=Qt.RightDockWidgetArea,
        )
        dockable.hide()

        # Main raster-view

        self._main_view = MainViewWidget(self._app_state)
        self.setCentralWidget(self._main_view)

        self._image_toolbar = self._main_view.get_toolbar()
        self.addToolBar(self._image_toolbar)
        self._image_toolbar.setObjectName("image_toolbar")  # Needed for UI persistence

        # Spectrum plot

        self._spectrum_plot = SpectrumPlot(self)
        dockable = self._make_dockable_pane(
            self._spectrum_plot,
            name="spectrum_plot",
            title=self.tr("Spectrum Plot"),
            icon=":/icons/spectrum-pane.svg",
            tooltip=self.tr("Show/hide the spectrum pane"),
            allowed_areas=Qt.LeftDockWidgetArea | Qt.RightDockWidgetArea,
            area=Qt.RightDockWidgetArea,
        )
        dockable.hide()

        # Dataset Information Window

        # TODO(donnie):  Why do we need a scroll area here?  The QTreeWidget is
        #     a scroll-area too!!
        self._dataset_info = DatasetInfoView(self._app_state)
        # scroll_area = QScrollArea()
        # scroll_area.setWidget(self.info_view)
        # scroll_area.setWidgetResizable(True)
        dockable = self._make_dockable_pane(
            self._dataset_info,
            name="dataset_info",
            title=self.tr("Dataset Info"),
            icon=":/icons/dataset-info.svg",
            tooltip=self.tr("Show/hide dataset information"),
            allowed_areas=Qt.LeftDockWidgetArea | Qt.RightDockWidgetArea,
            area=Qt.LeftDockWidgetArea,
        )
        dockable.hide()

        # Hook up widget events to their corresponding control functions.

        self._context_pane.click_pixel.connect(self._on_context_raster_pixel_select)
        self._context_pane.display_bands_change.connect(self._on_display_bands_change)

        self._main_view.viewport_change.connect(self._on_mainview_viewport_change)
        self._main_view.click_pixel.connect(self._on_mainview_raster_pixel_select)
        self._main_view.display_bands_change.connect(self._on_display_bands_change)
        self._main_view.roi_selection_changed.connect(self._on_roi_selection_changed)

        self._zoom_pane.viewport_change.connect(self._on_zoom_viewport_change)
        self._zoom_pane.click_pixel.connect(self._on_zoom_raster_pixel_select)
        self._zoom_pane.visibility_change.connect(self._on_zoom_visibility_changed)
        self._zoom_pane.display_bands_change.connect(self._on_display_bands_change)
        self._zoom_pane.roi_selection_changed.connect(self._on_roi_selection_changed)

        # EVENTS

        self._app_state.dataset_added.connect(self._on_dataset_added)
        self._app_state.dataset_removed.connect(self._on_dataset_removed)

        # TESTING ITEMS

        self._invisible_testing_widget = TestingWidget()

        # GUI PIECES WITH PERSISTENCE
        self._bandmath_dialog: BandMathDialog = None
        self._geo_ref_dialog: GeoReferencerDialog = None
        self._crs_creator_dialog: ReferenceCreatorDialog = None
        self._similarity_transform_dialog: SimilarityTransformDialog = None
        self._seamless_mosaic_dialog: SeamlessMosaicDialog = None
        self._config_dialog: AppConfigDialog = None

    def _init_menus(self):
        # Configure the menus based on the OS/platform
        system_name = platform.system()

        # Application menu

        if system_name == "Darwin":
            # macOS has an application menu that includes "about" and
            # "preferences" entries, and a "Quit XXXX" entry
            self._app_menu = self.menuBar().addMenu("WISER")

            act = self._app_menu.addAction(self.tr("About WISER"))
            act.setMenuRole(QAction.AboutRole)
            act.triggered.connect(self.show_about_dialog)

            act = self._app_menu.addAction(self.tr("Preferences..."))
            act.setMenuRole(QAction.PreferencesRole)
            act.triggered.connect(self.show_preferences)

            act = self._app_menu.addAction(self.tr("&Quit WISER"))
            act.setMenuRole(QAction.QuitRole)
            act.triggered.connect(self.quit_app)

        # File menu

        self._file_menu = self.menuBar().addMenu(self.tr("&File"))

        act = self._file_menu.addAction(self.tr("Open Project..."))
        act.setStatusTip(self.tr("Open a WISER project file, replacing the current session"))
        act.triggered.connect(self.on_open_project)

        act = self._file_menu.addAction(self.tr("Save Project"))
        act.setShortcuts(QKeySequence.Save)
        act.setStatusTip(self.tr("Save the current session to its project file"))
        act.triggered.connect(self.on_save_project)

        act = self._file_menu.addAction(self.tr("Save Project As..."))
        act.setShortcuts(QKeySequence.SaveAs)
        act.setStatusTip(self.tr("Save the current session to a new project file"))
        act.triggered.connect(self.on_save_project_as)

        self._file_menu.addSeparator()

        act = self._file_menu.addAction(self.tr("&Open..."))
        act.setShortcuts(QKeySequence.Open)
        # act.setStatusTip(self.tr('Open an existing project or file'))
        act.setStatusTip(self.tr("Open a raster dataset or spectral library"))
        act.triggered.connect(self.show_open_file_dialog)

        self._file_menu.addSeparator()

        act = self._file_menu.addAction(self.tr("Import regions of interest..."))
        act.triggered.connect(self.import_regions_of_interest)

        act = self._file_menu.addAction(self.tr("Import spectra from text file..."))
        act.triggered.connect(self.import_spectra_from_textfile)

        self._file_menu.addSeparator()

        self._save_dataset_menu = self._file_menu.addMenu(self.tr("Save dataset as..."))
        self._save_dataset_menu.setStatusTip(self.tr("Save a dataset or spectral library"))
        self._save_dataset_menu.setEnabled(False)

        self._close_dataset_menu = self._file_menu.addMenu(self.tr("Close dataset"))
        self._close_dataset_menu.setStatusTip(self.tr("Close a dataset or spectral library"))
        self._close_dataset_menu.setEnabled(False)

        self._file_menu.addSeparator()

        if system_name != "Darwin":
            act = self._file_menu.addAction(self.tr("Settings..."))
            act.setMenuRole(QAction.PreferencesRole)
            act.triggered.connect(self.show_preferences)

            self._file_menu.addSeparator()

            act = self._file_menu.addAction(self.tr("E&xit WISER"))
            act.setMenuRole(QAction.QuitRole)
            act.triggered.connect(self.quit_app)

        # View menu

        self._view_menu = self.menuBar().addMenu(self.tr("&View"))

        # Tools menu

        self._tools_menu = self.menuBar().addMenu(self.tr("&Tools"))

        act = self._tools_menu.addAction(self.tr("Band math..."))
        act.triggered.connect(self.show_bandmath_dialog)

        submenu = self._tools_menu.addMenu(self.tr("Data Analysis"))
        act = submenu.addAction(self.tr("Interactive Scatter Plot"))
        act.triggered.connect(self.show_scatter_plot_dialog)

        act = submenu.addAction(self.tr("Spectral Angle Mapper"))
        act.triggered.connect(self.show_spectral_angle_mapper_dialog)

        act = submenu.addAction(self.tr("Spectral Feature Fitting"))
        act.triggered.connect(self.show_spectral_feature_fitting_dialog)

        act = submenu.addAction(self.tr("Minimum Noise Fraction"))
        act.triggered.connect(self.show_mnf_dialog)

        act = submenu.addAction(self.tr("Mixture Tuned Matched Filter"))
        act.triggered.connect(self.show_mtmf_dialog)

        act = submenu.addAction(self.tr("Principal Component Analysis"))
        act.triggered.connect(self.show_pca_dialog)

        act = submenu.addAction(self.tr("Linear Unmixing"))
        act.triggered.connect(self.show_linear_unmixing_dialog)

        act = submenu.addAction(self.tr("K-means"))
        act.triggered.connect(self.show_kmeans_dialog)

        act = self._tools_menu.addAction(self.tr("Geo Reference"))
        act.triggered.connect(self.show_geo_reference_dialog)

        act = self._tools_menu.addAction(self.tr("Reference System Creator"))
        act.triggered.connect(self.show_reference_creator_dialog)

        act = self._tools_menu.addAction(self.tr("Similarity Transform"))
        act.triggered.connect(self.show_similarity_transform_dialog)

        act = self._tools_menu.addAction(self.tr("Mosaic"))
        act.triggered.connect(self.show_seamless_mosaic_dialog)

        # Help menu

        self._help_menu = self.menuBar().addMenu(self.tr("&Help"))

        # macOS has "About WISER" in the application menu instead.
        if platform.system() != "Darwin":
            act = self._help_menu.addAction(self.tr("About WISER"))
            act.setMenuRole(QAction.AboutRole)
            act.triggered.connect(self.show_about_dialog)

        act = self._help_menu.addAction(self.tr("Show WISER manual"))
        act.triggered.connect(self.show_wiser_manual)

    def _init_toolbars(self):
        act = add_toolbar_action(self._main_toolbar, ":/icons/open-image.svg", "Open image file", self)
        act.triggered.connect(self.show_open_file_dialog)

        self._main_toolbar.addSeparator()

        # If the bug-button feature flag is on, make a button that will trigger
        # an error, so that we can exercise online error reporting.
        if self._app_state.get_config("feature_flags.bug_button", default=False):

            def _raise_bug():
                raise Exception("Intentional exception for testing online bug reporting")

            act = add_toolbar_action(self._main_toolbar, ":/icons/bug.svg", "Generate an error!", self)
            act.triggered.connect(lambda checked=False: _raise_bug())

            self._main_toolbar.addSeparator()

    def _init_plugins(self):
        logger.info("Initializing plugins")
        logger.debug(f"sys.path = {sys.path}")
        logger.debug(f"sys.meta_path = {sys.meta_path}")

        plugin_paths = self._app_state.get_config("plugin_paths")
        logger.info(f"Adding plugin paths to WISER PYTHON_PATH:  {plugin_paths}")
        for p in plugin_paths:
            if not os.path.isdir(p):
                logger.warning(f'Plugin-path "{p}" doesn\'t exist; ignoring')
                continue

            if p not in sys.path:
                sys.path.append(p)
            else:
                logger.debug(f'Plugin-path "{p}" already in PYTHON_PATH; ignoring')

        logger.debug(f'Final PYTHON_PATH:  "{sys.path}"')

        # Permanent plugins (we keep them as plugins so future users can see how
        # cool plugins are made)
        permanent_plugins = [
            ("ContinuumRemovalPlugin", ContinuumRemovalPlugin()),
            ("SavGolayPlugin", SavGolayPlugin()),
        ]
        for pc_name, plugin_class in permanent_plugins:
            logger.debug(f'Instantiating plugin class "{pc_name}"')
            if not plugins.utils.is_plugin(plugin_class):
                logging.error(f'"{pc_name}" is not a recognized plugin type; skipping')
                continue

            self._app_state.add_plugin(pc_name, plugin_class)
            # Let "Tools"-menu plugins add their actions to the menu.
            if isinstance(plugin_class, plugins.ToolsMenuPlugin):
                plugin_class.add_tool_menu_items(self._tools_menu, self._app_state)

        # User added plugins
        plugin_classes = self._app_state.get_config("plugins")
        logger.info(f"Initializing plugin classes:  {plugin_classes}")
        for pc in plugin_classes:
            logger.debug(f'Instantiating plugin class "{pc}"')
            try:
                plugin = plugins.utils.instantiate(pc)

            except Exception:
                logging.exception(f'Couldn\'t instantiate plugin class "{pc}"!')
                continue

            if not plugins.utils.is_plugin(plugin):
                logging.error(f'"{pc}" is not a recognized plugin type; skipping')
                continue

            self._app_state.add_plugin(pc, plugin)

            # Let "Tools"-menu plugins add their actions to the menu.
            if isinstance(plugin, plugins.ToolsMenuPlugin):
                plugin.add_tool_menu_items(self._tools_menu, self._app_state)

    def _make_dockable_pane(self, widget, name, title, icon, tooltip, allowed_areas, area):
        dockable = DockablePane(
            widget,
            name,
            title,
            self._app_state,
            icon=icon,
            tooltip=tooltip,
            parent=self,
        )

        dockable.setAllowedAreas(allowed_areas)
        self.addDockWidget(area, dockable)

        # TODO(donnie):  Technically we don't need to get the icon and tooltip
        #     from the dockable, since we have it above.
        act = dockable.toggleViewAction()
        act.setIcon(dockable.get_icon())
        act.setToolTip(dockable.get_tooltip())

        self._view_menu.addAction(act)
        self._main_toolbar.addAction(act)

        return dockable

    def show_status_text(self, text: str, seconds: int = 0):
        self.statusBar().showMessage(text, seconds * 1000)

    def _on_dataset_added(self, ds_id: int, view_dataset: bool = True):
        self._update_dataset_menus()
        self._image_coords.update_coords(self._app_state.get_dataset(ds_id), None)

    def _on_dataset_removed(self, ds_id: int):
        self._update_dataset_menus()
        self._image_coords.forget_dataset(ds_id)
        self._image_coords.update_coords(None, None)
        self._pixel_value_widget.clear()

    def _update_dataset_menus(self):
        self._update_dataset_menu(self._save_dataset_menu, self._on_save_dataset)
        self._update_dataset_menu(self._close_dataset_menu, self._on_close_dataset)

    def _update_dataset_menu(self, menu, handler):
        menu.clear()

        for ds in self._app_state.get_datasets():
            act = menu.addAction(ds.get_name())
            act.setData(ds.get_id())
            act.triggered.connect(lambda checked=False, ds_id=ds.get_id(): handler(ds_id=ds_id))

        menu.setEnabled(self._app_state.num_datasets() > 0)

    def _on_save_dataset(self, ds_id: int, on_saved: Optional[Callable[[], None]] = None):
        dialog = SaveDatasetDialog(self._app_state, ds_id, parent=self)
        result = dialog.exec()
        # print(f'Save dialog result = {result}')

        if result == QDialog.Accepted:
            # Save the dataset to the specified file.

            # The chosen format may create multiple files; this path is expected
            # to be the one that GDAL needs for the specified format.

            path = dialog.get_save_path()
            self._app_state.update_cwd_from_path(path)

            format = dialog.get_save_format()
            config = dialog.get_config()

            logger.debug(f"Save-Dataset Config:\n{pprint.pformat(config)}")

            dataset = self._app_state.get_dataset(ds_id)
            return self._save_dataset_helper(dataset, path, format, config, on_saved=on_saved)
        return None

    def _save_dataset_helper(
        self, dataset, path, format, config, on_saved: Optional[Callable[[], None]] = None
    ):
        """
        We use the dataset helper to consolidate the actual saving functionality
        into one function. This way we can more easily test the saving functionality.

        The save runs on a worker thread via ``run_with_progress`` so it can report
        fine-grained per-band progress (and be cancelled) through both a progress
        dialog and the Activity Monitor.

        ``on_saved`` is called with no arguments on the GUI thread once the save
        succeeds.  It is not called if the save fails or is cancelled.
        """
        dataset_id = dataset.get_id()

        def _do_save(progress):
            self._app_state.get_loader().save_dataset_as(dataset, path, format, config, progress=progress)

        def _on_ok(_result):
            # Mark the dataset clean now that its contents are safely on disk.
            if dataset_id is not None and self._app_state.has_dataset(dataset_id):
                self._app_state.get_dataset(dataset_id).set_dirty(False)
            if on_saved is not None:
                on_saved()

        def _on_failed(message):
            logger.error("Save dataset failed: %s", message)
            QMessageBox.critical(
                self,
                self.tr("Save Failed"),
                self.tr("Could not save the dataset to {0}:\n\n{1}").format(path, message),
            )

        return run_with_progress(
            self._app_services,
            self,
            self.tr("Saving dataset"),
            _do_save,
            on_success=_on_ok,
            on_error=_on_failed,
            meta={"Dataset": dataset.get_name(), "Path": path},
        )

    def _on_close_dataset(self, ds_id: int):
        """
        Close the dataset.  A modified dataset asks Save / Discard / Cancel first.
        On Save the dataset is removed only after the save succeeds, so cancelling
        the Save As dialog or a failed save leaves it open.
        """
        dataset = self._app_state.get_dataset(ds_id)
        if dataset.is_dirty():
            response = QMessageBox.question(
                self,
                self.tr("Save modified dataset?"),
                self.tr("Dataset has unsaved changes.  Save it?"),
                QMessageBox.Save | QMessageBox.Discard | QMessageBox.Cancel,
                QMessageBox.Save,
            )

            if response == QMessageBox.Save:
                self._on_save_dataset(ds_id, on_saved=lambda: self._app_state.remove_dataset(ds_id))
                return
            if response != QMessageBox.Discard:
                return

        self._app_state.remove_dataset(ds_id)

    def _unsaved_datasets(self) -> List[RasterDataSet]:
        return [ds for ds in self._app_state.get_datasets() if ds.is_dirty()]

    def _resolve_unsaved_datasets(
        self, unsaved: List[RasterDataSet], question: str, proceed: Callable[[], None]
    ) -> bool:
        """
        Ask Save / Discard / Cancel about the ``unsaved`` datasets before an operation
        that would lose them.  Returns True only on Discard, when the operation may go
        ahead now.  On Save the datasets go through Save As one at a time and
        ``proceed`` is called once every save has succeeded; a cancelled Save As
        dialog or a failed or cancelled save ends it there, so ``proceed`` is never
        called and the datasets not yet saved stay modified.  A dataset removed
        before its turn comes ends it the same way, with the error raised.
        """
        names = "\n".join(ds.get_name() for ds in unsaved)
        response = QMessageBox.question(
            self,
            self.tr("Unsaved Datasets"),
            self.tr("These datasets have unsaved changes:\n\n{0}\n\n{1}").format(names, question),
            QMessageBox.Save | QMessageBox.Discard | QMessageBox.Cancel,
            QMessageBox.Save,
        )
        if response == QMessageBox.Save:
            self._saving_unsaved = True
            self._save_datasets_in_turn([ds.get_id() for ds in unsaved], proceed)
        return response == QMessageBox.Discard

    def _save_datasets_in_turn(self, ds_ids: List[int], proceed: Callable[[], None]) -> None:
        if not ds_ids:
            self._saving_unsaved = False
            proceed()
            return

        saved = []

        def _on_saved():
            saved.append(ds_ids[0])
            # Deferred so the finished save re-enables this window before the next
            # Save As dialog, which it parents, opens.
            QTimer.singleShot(0, lambda: self._save_datasets_in_turn(ds_ids[1:], proceed))

        def _on_finished():
            if not saved:
                self._saving_unsaved = False

        runner = None
        try:
            runner = self._on_save_dataset(ds_ids[0], on_saved=_on_saved)
        finally:
            if runner is None:
                self._saving_unsaved = False
        if runner is not None:
            # The runner is deleted however the save ends; one that never reported
            # success failed or was cancelled.
            runner.destroyed.connect(_on_finished)

    def quit_app(self):
        """
        User-triggered operation to exit the application.  Exits only once the
        main window has closed, so unsaved datasets are dealt with first.
        """
        if self.close():
            QApplication.exit(0)

    def closeEvent(self, event):
        if self._saving_unsaved:
            event.ignore()
            return
        unsaved = self._unsaved_datasets()
        if unsaved and not self._resolve_unsaved_datasets(
            unsaved, self.tr("Save them before quitting?"), self.quit_app
        ):
            event.ignore()
            return

        # TODO(donnie):  Maybe save Qt state?
        delete_all_files_in_folder(TEMP_FOLDER_PATH)
        self._clear_project_extract_dir()
        self._app_state.cancel_all_running_processes()
        self._app_services.close()
        super().closeEvent(event)

    def show_about_dialog(self, evt):
        """Shows the "About WISER" dialog in the user interface."""
        about = AboutDialog(self)
        about.exec()

    def start_update_check(self) -> None:
        """
        Starts the check for a newer WISER release (see update_check.py). Called by the
        launcher once the window is shown, never by tests or --smoke, so they make no
        network request.
        """
        self._update_checker = UpdateChecker(
            self._app_state.config(),
            lambda: self._app_state.config().save(os.path.join(self._config_path, "wiser-conf.json")),
            parent=self,
        )
        self._update_checker.update_available.connect(self._show_update_available)
        self._update_checker.start()

    def _show_update_available(self, new_version: str) -> None:
        """Shows a status-bar link to the release page of a newer WISER."""
        text = self.tr('<a href="{0}">WISER {1} is available</a>').format(RELEASES_PAGE, new_version)
        label = getattr(self, "_update_label", None)
        if label is None:
            label = QLabel(self)
            label.setTextFormat(Qt.RichText)
            label.setOpenExternalLinks(True)
            label.setToolTip(self.tr("Open the WISER release page. Turn this off in Preferences."))
            self.statusBar().insertPermanentWidget(0, label)
            self._update_label = label
        label.setText(text)

    def show_wiser_manual(self, evt):
        """Shows the WISER manual in a web browser."""
        webbrowser.open(ONLINE_WISER_MANUAL_URL)

    def show_preferences(self, evt=None, in_test_mode=False):
        """Shows the WISER preferences / config dialog."""
        self._config_dialog = AppConfigDialog(self._app_state, parent=self)
        if in_test_mode:
            self._config_dialog.show()
            # Save the configuration file
            self._app_state.config().save(os.path.join(self._config_path, "wiser-conf.json"))
        elif self._config_dialog.exec() == QDialog.Accepted:
            # Save the configuration file
            self._app_state.config().save(os.path.join(self._config_path, "wiser-conf.json"))

            # The only config property that is not applied automatically is the
            # BugSnag reporting configuration.  Do that here.
            auto_notify = self._app_state.config().get("general.online_bug_reporting")
            bug_reporting.set_enabled(auto_notify)

    def on_save_project(self, checked=False):
        """Save the session to its current project file, or prompt if there is none."""
        if self._current_project_path is None:
            return self.on_save_project_as()
        return self._save_project(
            self._current_project_path,
            resolver_for_excluded(self._app_state, self._current_excluded),
            self._current_excluded,
            self._current_self_contained,
        )

    def on_save_project_as(self, checked=False):
        """Prompt for what to include and where, then save a new project file."""
        dialog = SaveProjectDialog(
            self._app_state,
            parent=self,
            excluded=self._current_excluded,
            self_contained=self._current_self_contained,
        )
        if dialog.exec() != QDialog.Accepted:
            return None
        resolver = dialog.get_resolver()
        excluded = dialog.get_excluded()
        self_contained = dialog.get_self_contained()

        (path, _) = QFileDialog.getSaveFileName(
            self,
            self.tr("Save Project As"),
            self._app_state.get_current_dir(),
            self.tr("WISER project files (*{0})").format(ProjectBundle.EXTENSION),
        )
        if not path:
            return None
        if not path.lower().endswith(ProjectBundle.EXTENSION):
            path += ProjectBundle.EXTENSION

        return self._save_project(path, resolver, excluded, self_contained)

    def _save_project(self, path, resolver, excluded, self_contained):
        """Write the project on the scheduler, behind a progress dialog.

        Copying and compressing a dataset's pixels is slow enough to freeze the window
        for a noticeable time -- a self-contained save of a large cube for much longer --
        so the work runs off the GUI thread with the main window disabled until it
        finishes.  Cancelling abandons the save: the destination is only replaced once
        the archive is complete, so the project that was there is still there.
        """

        def on_saved(_result):
            self._current_project_path = path
            self._current_excluded = set(excluded)
            self._current_self_contained = self_contained
            self._app_state.update_cwd_from_path(path)
            self.statusBar().showMessage(self.tr("Saved project to {0}").format(path), 5000)

        def on_failed(message):
            logger.error("Failed to save project: %s", message)
            QMessageBox.critical(
                self,
                self.tr("Save Failed"),
                self.tr("Could not save the project:\n\n{0}").format(message),
            )

        return run_with_progress(
            self._app_services,
            self,
            self.tr("Saving Project"),
            save_project,
            self._app_state,
            path,
            resolver,
            self_contained,
            opened_root=self._project_extract_dir,
            on_success=on_saved,
            on_error=on_failed,
            description=self.tr("Writing project file…"),
        )

    def on_open_project(self, checked=False):
        """
        Open a project file, replacing the current session after confirmation.  When
        datasets have unsaved changes the confirmation is the Save / Discard / Cancel
        question, and on Save the open goes ahead once they have all saved.
        """
        if self._saving_unsaved:
            return None
        unsaved = self._unsaved_datasets()
        if unsaved:
            if not self._resolve_unsaved_datasets(
                unsaved,
                self.tr("Opening a project discards the current session.  Save them first?"),
                self._choose_and_open_project,
            ):
                return None
        else:
            reply = QMessageBox.question(
                self,
                self.tr("Open Project"),
                self.tr("Opening a project discards the current session.  Continue?"),
            )
            if reply != QMessageBox.Yes:
                return None

        return self._choose_and_open_project()

    def _choose_and_open_project(self):
        (path, _) = QFileDialog.getOpenFileName(
            self,
            self.tr("Open Project"),
            self._app_state.get_current_dir(),
            self.tr("WISER project files (*{0})").format(ProjectBundle.EXTENSION),
        )
        if not path:
            return None

        # A zipped project extracts to a directory that must outlive the load, since
        # sidecar datasets are read from it lazily.  The *current* session may still be
        # reading from the one it was opened from, so it is kept until this open has
        # actually replaced the session -- an open that fails or is cancelled must not
        # pull the data out from under the session the user still has.
        extract_dir = tempfile.mkdtemp(prefix="wiser-project-")

        # Unpacking a self-contained project copies out every image it holds, so it runs
        # on the scheduler behind a progress dialog.  Only the *restore* touches the
        # session, and that happens below on the GUI thread -- so a cancelled or failed
        # open leaves the current session exactly as it was, nothing half-replaced.
        return run_with_progress(
            self._app_services,
            self,
            self.tr("Opening Project"),
            open_bundle,
            path,
            extract_dir,
            on_success=lambda bundle: self._restore_project(bundle, path, extract_dir),
            on_error=lambda message: self._on_open_failed(message, extract_dir),
            description=self.tr("Unpacking project file…"),
        )

    def _restore_project(self, bundle, path, extract_dir):
        """Restore an unpacked bundle into the session (GUI thread: this fires reloads)."""
        try:
            report = restore_bundle(bundle, self._app_state)
        except ProjectTooNewError as e:
            shutil.rmtree(extract_dir, ignore_errors=True)
            QMessageBox.critical(self, self.tr("Cannot Open Project"), str(e))
            return
        except ProjectDatasetGridError as e:
            # The restore cleared the session, so it is no longer the project last
            # opened or saved; a plain Save must not overwrite that file with it.
            shutil.rmtree(extract_dir, ignore_errors=True)
            self._clear_project_extract_dir()
            self._current_project_path = None
            # clear_session restarts dataset ids, so remembered exclusions would
            # name unrelated datasets added later.
            self._current_excluded = set()
            self._current_self_contained = False
            QMessageBox.critical(self, self.tr("Cannot Open Project"), str(e))
            return
        except Exception as e:
            shutil.rmtree(extract_dir, ignore_errors=True)
            logger.exception("Failed to open project")
            QMessageBox.critical(
                self,
                self.tr("Open Failed"),
                self.tr("Could not open the project:\n\n{0}").format(e),
            )
            return

        # The session is the new project now, so nothing reads from the old extract
        # directory any more and it can go.
        self._clear_project_extract_dir()
        self._project_extract_dir = extract_dir
        self._current_project_path = path
        # The session now *is* the project, so a re-save writes all of it; the exclusions
        # that produced the file were applied when it was written.
        self._current_excluded = set()
        # Re-saving keeps the opened project's own storage mode: a project whose
        # datasets all restored from its bundle was saved self-contained.  Results a
        # referenced project copied in are copied again on every save regardless.
        self._current_self_contained = project_embeds_datasets(
            self._app_state, self._project_extract_dir or path
        )
        self._app_state.update_cwd_from_path(path)
        self._warn_dropped_on_load(report)

    def _on_open_failed(self, message, extract_dir):
        # Only this open's directory goes; the session still has the one it is using.
        shutil.rmtree(extract_dir, ignore_errors=True)
        logger.error("Failed to open project: %s", message)
        QMessageBox.critical(
            self,
            self.tr("Open Failed"),
            self.tr("Could not open the project:\n\n{0}").format(message),
        )

    def _clear_project_extract_dir(self):
        """Remove the temp directory a zipped project was extracted into, if any."""
        if self._project_extract_dir:
            shutil.rmtree(self._project_extract_dir, ignore_errors=True)
            self._project_extract_dir = None

    def _warn_dropped_on_load(self, report):
        """Warn about any items that could not be restored during a load."""
        dropped = {section: items for section, items in report.items() if items}
        if not dropped:
            return
        lines = [
            self.tr("{0}: {1} item(s)").format(section, len(items)) for section, items in dropped.items()
        ]
        QMessageBox.warning(
            self,
            self.tr("Project Opened With Warnings"),
            self.tr("Some items could not be restored:\n\n{0}").format("\n".join(lines)),
        )

    def show_open_file_dialog(self, evt):
        """
        Shows the "Open File..." dialog in the user interface.  If the user
        successfully chooses a file, the open_file() method is called to
        perform the actual operation of opening the file.
        """

        # Filters offered in the file-open dialog, each paired with the raster
        # format it selects.  Choosing a specific filter is taken as a statement
        # of what the file *is*, and forces that format rather than detecting
        # one -- which matters for files two formats can both read.  None means
        # "work it out from the file".
        supported_formats = [
            (
                self.tr(
                    "All supported files (*.img *.hdr *.dat *.tiff *.tif *.tfw *.nc *.sli "
                    "*.JP2 *.PDS *.lbl *.xml *.asc *.fits)"
                ),
                None,
            ),
            (self.tr("ENVI raster files (*.img *.hdr *.dat)"), "ENVI"),
            (self.tr("TIFF raster files (*.tiff *.tif *.tfw)"), "GTiff"),
            (self.tr("NetCDF raster files (*.nc)"), "NetCDF"),
            (self.tr("JP2 files (*.JP2)"), "JP2"),
            (self.tr("PDS3 raster files (*.PDS *.img *.lbl)"), "PDS3"),
            (self.tr("PDS4 raster files (*.xml)"), "PDS4"),
            (self.tr("FITS raster files (*.fits *.fit *.fts)"), "FITS"),
            (self.tr("ASCII Grid files (*.asc)"), "ASCII"),
            # Spectral libraries are not raster formats; open_file() recognizes
            # them before the raster loader is consulted.
            (self.tr("ENVI spectral libraries (*.sli *.hdr)"), None),
            # Forces the registry's GDAL catch-all rather than re-running
            # detection, so a file WISER's native formats mis-identify can
            # still be handed straight to GDAL.
            (self.tr("Try luck with GDAL (*)"), "GDAL"),
        ]
        format_for_filter = dict(supported_formats)

        # Let the user select one or more files to open.
        selected_files, selected_filter = QFileDialog.getOpenFileNames(
            self,
            self.tr("Open Spectral Data File"),
            self._app_state.get_current_dir(),
            ";;".join(text for text, _ in supported_formats),
        )
        chosen_format = format_for_filter.get(selected_filter)

        for filename in selected_files:
            try:
                # Open the file on the application state.
                self._app_state.open_file(filename, format=chosen_format)
            except Exception as e:
                mbox = QMessageBox(
                    QMessageBox.Critical,
                    self.tr("Could not open file"),
                    self.tr("The file {0} could not be opened.").format(filename),
                    QMessageBox.Ok,
                    parent=self,
                )

                mbox.setInformativeText(str(e))
                mbox.setDetailedText(traceback.format_exc())

                mbox.exec()

    def save_qt_settings(self):
        """
        Save the Qt application state (window geometry, and state of toolbars
        and dock widgets) using the platform-independent QSettings mechanism.
        This is used when the user doesn't want to use the project-settings JSON
        file to save and load settings.
        """
        # TODO(donnie):  Store company/app name in some central constants file
        settings = QSettings("Caltech", "WISER")
        settings.setValue("geometry", self.saveGeometry())
        settings.setValue("window-state", self.saveState())

    def load_qt_settings(self):
        """
        Load the Qt application state (window geometry, and state of toolbars
        and dock widgets) using the platform-independent QSettings mechanism.
        This is used when the user doesn't want to use the project-settings JSON
        file to save and load settings.
        """
        # TODO(donnie):  Store company/app name in some central constants file
        settings = QSettings("Caltech", "WISER")
        self.restoreGeometry(settings.value("geometry"))
        self.restoreState(settings.value("window-state"))

    def import_regions_of_interest(self):
        """Imports ROIs from a GeoJSON file onto the dataset of the Main View's active tile."""
        self._main_view._on_import_regions_of_interest(self._main_view.get_active_rasterview())

    def import_spectra_from_textfile(self):
        selected = QFileDialog.getOpenFileName(
            self,
            self.tr("Import Spectra from Text File"),
            self._app_state.get_current_dir(),
            self.tr("Text files (*.txt);;All Files (*)"),
        )

        if selected[0]:
            # The user selected a file to import.  Load it, then show the dialog
            # for interpreting/understanding the spectral data.

            path = selected[0]
            self._app_state.update_cwd_from_path(path)

            dialog = ImportSpectraTextDialog(path, parent=self)

            result = dialog.exec()
            if result == QDialog.Accepted:
                spectra = dialog.get_spectra()
                library = ListSpectralLibrary(spectra, path=path)
                self._app_state.add_spectral_library(library)

    def show_bandmath_dialog(self):
        if not self._bandmath_dialog:
            self._bandmath_dialog = BandMathDialog(self._app_state, parent=self)
        if self._bandmath_dialog.exec() == QDialog.Accepted:
            expression = self._bandmath_dialog.get_expression()
            expr_info = self._bandmath_dialog.get_expression_info()
            variables = self._bandmath_dialog.get_variable_bindings()
            result_name = self._bandmath_dialog.get_result_name()
            batch_enabled = self._bandmath_dialog.is_batch_processing_enabled()
            load_into_wiser = self._bandmath_dialog.load_results_into_wiser()

            logger.info(
                f"Evaluating band-math expression:  {expression}\n"
                + f"Variable bindings:\n{pprint.pformat(variables)}\n"
                + f"Result name:  {result_name}"
            )

            # Collect functions from all plugins.
            functions = get_plugin_fns(self._app_state)

            try:
                if not result_name:
                    result_name = self.tr("Computed")

                activity_monitor = self._activity_monitor
                activity_monitor_meta = {
                    "Expression": expression,
                    "Result Name": result_name,
                }
                activity_id = activity_monitor.register_task(
                    "Bandmath Evaluation",
                    meta=activity_monitor_meta,
                    cancel_callback=None,
                )

                running_text = self.tr(
                    "Band math is running: {0}. Progress is in the Activity Monitor."
                ).format(expression)

                def clear_running_text():
                    # Leave a message that a later job or another action has shown.
                    if self.statusBar().currentMessage() == running_text:
                        self.statusBar().clearMessage()

                def success_callback(results):
                    clear_running_text()
                    self._activity_monitor.set_task_finished(activity_id=activity_id)
                    bandmath_success_callback(
                        parent=self,
                        app_state=self._app_state,
                        results=results,
                        expression=expression,
                        batch_enabled=batch_enabled,
                        load_into_wiser=load_into_wiser,
                    )

                def error_callback(task):
                    clear_running_text()
                    bandmath_error_callback(self._activity_monitor, activity_id, task)

                process_manager = bandmath.start_bandmath_evaluation(
                    succeeded_callback=success_callback,
                    status_callback=partial(
                        bandmath_progress_callback,
                        self._activity_monitor,
                        activity_id,
                    ),
                    error_callback=error_callback,
                    cancelled_callback=lambda task: clear_running_text(),
                    bandmath_expr=expression,
                    expr_info=expr_info,
                    app_state=self._app_state,
                    result_name=result_name,
                    cache=self._data_cache,
                    variables=variables,
                    functions=functions,
                )
                if isinstance(process_manager, ProcessManager):
                    self.show_status_text(running_text)
            except bandmath.BandMathMemoryError as e:
                self._activity_monitor.remove_task(activity_id)
                QMessageBox.critical(self, self.tr("Not Enough Memory for Band Math"), str(e))
                return
            except Exception as e:
                logger.exception("Couldn't evaluate band-math expression")
                QMessageBox.critical(
                    self,
                    self.tr("Bandmath Evaluation Error"),
                    self.tr("Couldn't evaluate band-math expression")
                    + f"\n{expression}\n"
                    + self.tr("Reason:")
                    + f"\n{e}",
                )
                return

    def show_spectral_angle_mapper_dialog(self):
        dlg = SAMTool(self._app_state, parent=self)
        dlg.setAttribute(Qt.WA_DeleteOnClose, True)
        dlg.show()

    def show_spectral_feature_fitting_dialog(self):
        dlg = SFFTool(self._app_state, parent=self)
        dlg.setAttribute(Qt.WA_DeleteOnClose, True)
        dlg.show()

    def show_scatter_plot_dialog(self):
        self._main_view.on_scatter_plot_2D()

    def show_mnf_dialog(self):
        dlg = MinimumNoiseFractionDialog(self._app_state, self._app_services, parent=self)
        dlg.setAttribute(Qt.WA_DeleteOnClose, True)
        dlg.select_dataset(None)
        dlg.show()
        dlg.raise_()
        dlg.activateWindow()

    def show_mtmf_dialog(self):
        self._mtmf_dialog = MTMFDialog(self._app_state, self._app_services, parent=self)
        self._mtmf_dialog.show()
        self._mtmf_dialog.raise_()
        self._mtmf_dialog.activateWindow()

    def show_pca_dialog(self):
        rasterview = self._main_view.get_rasterview()
        dataset = rasterview.get_raster_data() if rasterview is not None else None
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

    def show_kmeans_dialog(self):
        self._kmeans_dialog = KMeansDialog(self._app_state, self._app_services, parent=self)
        self._kmeans_dialog.select_dataset(None)
        self._kmeans_dialog.show()
        self._kmeans_dialog.raise_()
        self._kmeans_dialog.activateWindow()

    def show_linear_unmixing_dialog(self):
        if not hasattr(self, "_linear_unmixing_dialog") or self._linear_unmixing_dialog is None:
            self._linear_unmixing_dialog = LinearUnmixingDialog(
                self._app_state, self._app_services, parent=self
            )
            self._linear_unmixing_dialog.select_dataset(None)
        self._linear_unmixing_dialog.show()
        self._linear_unmixing_dialog.raise_()
        self._linear_unmixing_dialog.activateWindow()

    def show_geo_reference_dialog(self, in_test_mode=False):
        if self._geo_ref_dialog is None:
            self._geo_ref_dialog = GeoReferencerDialog(self._app_state, self._app_services, parent=self)
        # Note the best solution to the inability to properly close QDialogs
        # in our tests, but for now it gets the job done
        if not in_test_mode:
            self._geo_ref_dialog.exec_()
        else:
            self._geo_ref_dialog.show()

    def show_reference_creator_dialog(self, in_test_mode=False):
        if self._crs_creator_dialog is None:
            self._crs_creator_dialog = ReferenceCreatorDialog(self._app_state, parent=self)
        if not in_test_mode:
            if self._crs_creator_dialog.exec_() == QDialog.Accepted:
                pass
        else:
            self._crs_creator_dialog.show()

    def show_similarity_transform_dialog(self, in_test_mode=False):
        if self._similarity_transform_dialog is None:
            self._similarity_transform_dialog = SimilarityTransformDialog(
                self._app_state, self._app_services, parent=self
            )
        # Non-modal: the transform now runs off-thread with a cancelable progress modal
        # (like the Seamless Mosaic dialog), so the dialog must stay non-modal for the
        # progress dialog's Cancel button to remain clickable and the main window usable.
        self._similarity_transform_dialog.show()
        self._similarity_transform_dialog.raise_()
        self._similarity_transform_dialog.activateWindow()

    def get_current_display_bands(self, dataset: RasterDataSet) -> Optional[Tuple[int, ...]]:
        """
        Return the display bands currently selected for ``dataset`` in the main view,
        or ``None`` if the dataset is not currently shown there.

        This is the live per-dataset band selection the user sees in the main view
        (kept in ``RasterPane._display_bands``, mutated by the band chooser). The
        Seamless Mosaic uses it -- in preference to the dataset's stored defaults --
        to decide which bands to bake into a scene's display-only preview (#677),
        honoring a user's band-chooser choice rather than silently reverting to
        defaults. ``None`` means "never shown in the main view", in which case the
        mosaic falls back to ``find_display_bands(dataset)``.

        Exposed as a narrow public accessor so the mosaic depends on this surface
        rather than reaching into the main view's ``RasterPane`` internals.
        """
        if dataset is None:
            return None
        return self._main_view.get_display_bands().get(dataset.get_id())

    def show_seamless_mosaic_dialog(self, in_test_mode=False):
        if self._seamless_mosaic_dialog is None:
            self._seamless_mosaic_dialog = SeamlessMosaicDialog(
                self._app_state,
                self._app_services,
                display_bands_resolver=self.get_current_display_bands,
                parent=self,
            )
        # Non-modal: the mosaic is a long-lived, multi-step workflow (add scenes,
        # reorder, export), so it stays open alongside the main window.
        self._seamless_mosaic_dialog.show()
        self._seamless_mosaic_dialog.raise_()
        self._seamless_mosaic_dialog.activateWindow()

    def show_dataset_coords(self, dataset: RasterDataSet, ds_point):
        """
        Show a specific point in the specified dataset.  This method uses the
        internal WISER main-view pixel-select mechanism so that all the other
        peripheral things also happen correctly.
        """
        rv_pos = self._main_view.is_showing_dataset(dataset)
        if rv_pos is None:
            rv_pos = (0, 0)
            self._main_view.show_dataset(dataset)

        self._on_mainview_raster_pixel_select(rv_pos, ds_point, recenter_mode=RecenterMode.IF_NOT_VISIBLE)

    def update_all_rasterpanes(self):
        """
        Refreshes all the rasterviews
        """
        self._context_pane.update_all_rasterviews()
        self._main_view.update_all_rasterviews()
        self._zoom_pane.update_all_rasterviews()

    def update_all_rasterpane_displays(self):
        """
        Refreshes all the rasterviews
        """
        self._context_pane.update_all_rasterview_displays()
        self._main_view.update_all_rasterview_displays()
        self._zoom_pane.update_all_rasterview_displays()

    def _update_image_coords(self, dataset: Optional[RasterDataSet], ds_point):
        """
        Update the image-coordinates widget in the status bar.
        """
        if dataset is None:
            return

        pixel_coord = ds_point.toTuple()
        self._image_coords.update_coords(dataset, pixel_coord)

    def _update_pixel_values(self, dataset: Optional[RasterDataSet], ds_point, rasterview_position):
        """
        Update the pixel-value widget in the status bar with the raw data
        values of the currently-displayed bands at the clicked pixel.
        """
        if dataset is None:
            return

        rasterview = self._main_view.get_rasterview(rasterview_position)
        display_bands = rasterview.get_display_bands() if rasterview is not None else None

        pixel_coord = ds_point.toTuple()
        self._pixel_value_widget.update_pixel_values(dataset, pixel_coord, display_bands)

    def get_spectrum_plot(self) -> SpectrumPlot:
        return self._spectrum_plot

    def _on_display_bands_change(self, ds_id: int, bands: Tuple, colormap: Optional[str], is_global: bool):
        """
        When the user changes the display bands used in one of the raster panes,
        the pane will fire an event that the application controller can receive,
        if other raster panes also need to be updated.
        """
        logger.debug(f"on_display_bands_change({ds_id}, {bands}, " + f"{str_or_none(colormap)}, {is_global})")
        if is_global:
            self._context_pane.set_display_bands(ds_id, bands, colormap=colormap)
            self._main_view.set_display_bands(ds_id, bands, colormap=colormap)
            self._zoom_pane.set_display_bands(ds_id, bands, colormap=colormap)

    def _on_roi_selection_changed(self, roi, selection):
        # To be simple, we just refresh all rasterviews.  We could be more
        # clever in the future if this turns out to be prohibitively slow.
        self._context_pane.update_all_rasterviews()
        self._main_view.update_all_rasterviews()
        self._zoom_pane.update_all_rasterviews()

    def _on_context_raster_pixel_select(self, rasterview_position, ds_point):
        """
        When the user clicks the mouse in the context pane, the main view is
        updated to show that location in the center of the main window.
        """
        # In the context pane, the rasterview position should always be (0, 0).
        assert rasterview_position == (0, 0)

        self._main_view.make_reference_point_visible(
            ds_point.x(), ds_point.y(), self._context_pane.get_rasterview(rasterview_position)
        )

    def _on_mainview_viewport_change(self, rasterview_position):
        """
        When the user scrolls the viewport in the main view, the context pane
        is updated to show the visible area.
        """
        # TODO(donnie):  Handle this!!  Need to iterate through all raster-views
        #     and draw their viewports in the context pane.  If the main view
        #     has linked scrolling enabled, we only need to draw one box though.
        if rasterview_position is None:
            return

        # In the context pane we just want to show the currently selected dataset.
        # The function _get_compatible_dataset is used to filter any view that
        # doesn't belong to the context pane's dataset.
        visible_region = self._main_view.get_all_regions()
        rasterview = self._main_view.get_all_rasterviews()

        self._context_pane.set_viewport_highlight(visible_region, rasterview)

    def _on_mainview_raster_pixel_select(
        self, rasterview_position, ds_point, recenter_mode=RecenterMode.NEVER
    ):
        """
        When the user clicks in the main view, the following things happen:
        *   The pixel is shown in the center of the zoom pane, and a selection
            reticle is shown around the pixel.
        *   The spectrum of the pixel is shown in the spectrum-plot view.

        These operations occur whether the above panes are visible or not, so
        that if they were hidden and are then shown, they will still contain the
        relevant information.
        """
        if self._app_state.num_datasets() == 0:
            return

        # Get the dataset of the main view.  If no dataset is being displayed,
        # this is a no-op.
        ds = self._main_view.get_current_dataset(rasterview_position)
        if ds is None:
            # The clicked-on rasterview has no dataset loaded; ignore.
            return

        self._update_image_coords(ds, ds_point)
        self._update_pixel_values(ds, ds_point, rasterview_position)

        # If the spectrum-plot window has a specific dataset to pull spectra
        # from, use that dataset instead of the raster-view's dataset.
        # Otherwise, just use the raster-view's dataset.
        spectrum_ds = self._spectrum_plot.get_spectrum_dataset()
        if spectrum_ds is None:
            spectrum_ds = ds

        # App behavior varies when we are in linked mode vs. not in linked mode
        if self._main_view.is_scrolling_linked():
            # Linked scrolling:  Don't change the dataset of any other panes;
            # just show the corresponding data in those panes' datasets.

            sel = SinglePixelSelection(ds_point, ds)

            self._context_pane.show_dataset(ds)

            self._main_view.set_pixel_highlight(sel, recenter=RecenterMode.IF_NOT_VISIBLE)

            # The zoom pane shows the clicked dataset when its own dataset
            # cannot follow the clicked location.
            zoom_ds = self._zoom_pane.get_current_dataset()
            if zoom_ds is None or zoom_ds.determine_link_state(ds) == GeographicLinkState.NO_LINK:
                self._zoom_pane.show_dataset(ds)
            self._zoom_pane.set_pixel_highlight(sel)

            # Set the "active spectrum" based on the current config and the
            # appropriate dataset
            self._update_linked_active_spectrum(ds, spectrum_ds, ds_point)

        else:
            # Non-linked scrolling:  Change the dataset of other panes before
            # updating them to show the clicked data.

            sel = SinglePixelSelection(ds_point, ds)

            self._context_pane.show_dataset(ds)

            self._main_view.set_pixel_highlight(sel, recenter=recenter_mode)

            self._zoom_pane.show_dataset(ds)
            self._zoom_pane.set_pixel_highlight(sel)

            # Set the "active spectrum" based on the current config and the
            # appropriate dataset
            self._update_linked_active_spectrum(ds, spectrum_ds, ds_point)

    def _on_zoom_visibility_changed(self, visible):
        """
        Showing or hiding the zoom pane never scrolls the Main View.  When the
        zoom pane is shown and the center of its visible area lies outside the
        visible area of the Main View raster-view showing the same dataset, the
        zoom pane is centered on that raster-view's visible area.
        """
        zoom_rv = self._zoom_pane.get_rasterview()
        dataset = zoom_rv.get_raster_data()
        if visible and dataset is not None:
            rv_pos = self._main_view.is_showing_dataset(dataset)
            if rv_pos is not None:
                main_rv = self._main_view.get_rasterview(rv_pos)
                zoom_x, zoom_y = zoom_rv.get_visible_region_center()
                if not main_rv.get_visible_region().contains(int(zoom_x), int(zoom_y)):
                    with QSignalBlocker(self._zoom_pane):
                        zoom_rv.make_point_visible(*main_rv.get_visible_region_center())

        self._update_zoom_viewport_highlight(scroll_main_view=False)

    def _on_zoom_viewport_change(self, rasterview_position):
        """
        When the user scrolls the viewport in the zoom pane, the main view
        is updated to show the visible area.
        """
        # We can ignore rasterview_position since the zoom pane always has only
        # one raster-view.
        self._update_zoom_viewport_highlight()

    def _update_zoom_viewport_highlight(self, scroll_main_view: bool = True):
        visible_area = None
        rv = self._zoom_pane.get_rasterview()
        if self._zoom_pane.isVisible():
            visible_area = self._zoom_pane.get_rasterview().get_visible_region()

        self._main_view.set_viewport_highlight(visible_area, rv, scroll_to_viewport=scroll_main_view)

    def _on_zoom_raster_pixel_select(self, rasterview_position, ds_point):
        """
        When the user clicks in the zoom pane, the following things happen:
        *   A selection reticle is shown around the pixel.
        *   The spectrum of the pixel is shown in the spectrum-plot view.

        These operations occur whether the above panes are visible or not, so
        that if they were hidden and are then shown, they will still contain the
        relevant information.
        """
        # In the zoom pane, the rasterview position should always be (0, 0).
        assert rasterview_position == (0, 0)

        if self._app_state.num_datasets() == 0:
            return

        # Get the dataset of the main view.  If no dataset is being displayed,
        # this is a no-op.
        ds = self._zoom_pane.get_current_dataset()
        if ds is None:
            # The clicked-on rasterview has no dataset loaded; ignore.
            return

        self._update_image_coords(ds, ds_point)
        self._update_pixel_values(ds, ds_point, rasterview_position)

        # If the spectrum-plot window has a specific dataset to pull spectra
        # from, use that dataset instead of the raster-view's dataset.
        # Otherwise, just use the raster-view's dataset.
        spectrum_ds = self._spectrum_plot.get_spectrum_dataset()
        if spectrum_ds is None:
            spectrum_ds = ds

        # App behavior varies when we are in linked mode vs. not in linked mode
        if self._main_view.is_scrolling_linked():
            # Linked scrolling:  Don't change the dataset of any other panes;
            # just show the corresponding data in those panes' datasets.

            sel = SinglePixelSelection(ds_point, ds)

            # Update the main and zoom windows to show the selected dataset and pixel.
            self._main_view.set_pixel_highlight(sel, recenter=RecenterMode.IF_NOT_VISIBLE)
            self._zoom_pane.set_pixel_highlight(sel, recenter=RecenterMode.NEVER)

            # Set the "active spectrum" based on the current config and the
            # appropriate dataset
            self._update_linked_active_spectrum(ds, spectrum_ds, ds_point)

        else:
            # Non-linked scrolling:  Change the dataset of other panes before
            # updating them to show the clicked data.

            sel = SinglePixelSelection(ds_point, ds)

            self._context_pane.show_dataset(ds)

            # If the dataset isn't showing in the main viewing area, show it.
            # Rationale:  The visible area of the zoom-pane is also indicated
            # in the main viewing area.
            if not self._main_view.is_showing_dataset(ds):
                self._main_view.show_dataset(ds)

            self._main_view.set_pixel_highlight(sel, recenter=RecenterMode.IF_NOT_VISIBLE)

            self._zoom_pane.set_pixel_highlight(sel, recenter=RecenterMode.NEVER)

            # Set the "active spectrum" based on the current config and the
            # appropriate dataset
            self._update_linked_active_spectrum(ds, spectrum_ds, ds_point)

    def _update_linked_active_spectrum(self, dataset, spectrum_dataset, ds_point):
        """
        Set the "active spectrum" from ``spectrum_dataset`` at the pixel linked
        to ``ds_point`` in ``dataset``, or at ``ds_point`` itself when the two
        are the same dataset.  The active spectrum is cleared if
        ``spectrum_dataset`` cannot be linked with ``dataset``, or the linked
        pixel is outside ``spectrum_dataset``.
        """
        if spectrum_dataset is dataset:
            self._update_active_spectrum(dataset, ds_point)
            return
        target = reference_pixel_to_target_pixel_ds(ds_point.toTuple(), dataset, spectrum_dataset)
        if target is None or not spectrum_dataset.is_pixel_in_image_bounds(target):
            self._app_state.set_active_spectrum(None)
            return
        self._update_active_spectrum(spectrum_dataset, QPoint(*target))

    def _update_active_spectrum(self, dataset, ds_point):
        """
        Set the "active spectrum" based on the current config, and the
        specified dataset and coordinate.
        """
        area = (
            self._app_state.get_config("spectra.default_area_avg_x", as_type=int),
            self._app_state.get_config("spectra.default_area_avg_y", as_type=int),
        )
        mode = self._app_state.get_config(
            "spectra.default_area_avg_mode", as_type=lambda s: SpectrumAverageMode[s]
        )
        spectrum = SpectrumAtPoint(dataset, ds_point.toTuple(), area, mode)
        self._app_state.set_active_spectrum(spectrum)
