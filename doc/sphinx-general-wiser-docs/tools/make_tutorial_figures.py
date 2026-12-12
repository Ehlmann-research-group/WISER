#!/usr/bin/env python
"""Regenerate the screenshots used by the WISER tutorials.

Every figure in ``source/tutorials/`` is produced by a *scene* in this file: a
function that drives the real WISER application through the same steps a reader
follows, then grabs the widget it is talking about. Re-running this script
re-shoots the whole set, so the tutorials cannot drift away from the UI.

Usage
-----
    python doc/sphinx-general-wiser-docs/tools/make_tutorial_figures.py --list
    python doc/sphinx-general-wiser-docs/tools/make_tutorial_figures.py --only first_look
    python doc/sphinx-general-wiser-docs/tools/make_tutorial_figures.py          # everything

    # on a headless Linux box
    xvfb-run -a python doc/sphinx-general-wiser-docs/tools/make_tutorial_figures.py

Figures are written to ``source/_static/tutorials/``, or to ``--out DIR`` (an
absolute path). The scheduled CI smoke run (``.github/workflows/tutorial-smoke.yml``)
uses ``--out`` so it never touches the committed figures.

The script exits 1 if any scene raises. A scene raises when a dialog it drives
has changed shape, a background task does not finish within its timeout, or a
widget it expects is missing.

Data
----
Scenes use the fixtures in ``src/test_utils/``, which ship with the repository.

Prerequisites: the generated Qt modules must exist --
``make -C src/wiser/gui && make -C src generated``.
"""

from __future__ import annotations

import argparse
import multiprocessing
import os
import sys
import time
import traceback
from pathlib import Path
from typing import Callable, Dict, Optional

REPO_ROOT = Path(__file__).resolve().parents[3]
SRC = REPO_ROOT / "src"
DATA = SRC / "test_utils" / "test_datasets"
SPECTRA_DIR = SRC / "test_utils" / "test_spectra"
OUT = Path(__file__).resolve().parents[1] / "source" / "_static" / "tutorials"

sys.path.insert(0, str(SRC))
os.chdir(SRC)

# Qt must be told to render offscreen before QApplication exists. Leaving this
# unset on a desktop pops real windows up in front of whoever is running the
# script; the grab is identical either way.
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtCore import QPoint, Qt, QTimer  # noqa: E402
from PySide6.QtWidgets import QApplication, QDialog, QMainWindow  # noqa: E402

from test_utils.test_model import WiserTestModel  # noqa: E402

# --------------------------------------------------------------------------
# Datasets
# --------------------------------------------------------------------------

# Bundled fixtures -- small, and present in every checkout.
CAMPUS = DATA / "caltech_4_100_150_nm.hdr"  # 150x150, 4 bands, AVIRIS over Caltech
CUBE = DATA / "caltech_425_7_7_nm.hdr"  # 7x7, 425 AVIRIS bands
SWIR = DATA / "caltech_15_20_22_bb.hdr"  # 20x22, 15 SWIR bands, has a bad-band list
BOARD = DATA / "circuit_4_100_150_um.hdr"  # 150x150, 4 bands, circuit board
USGS_LIB = SPECTRA_DIR / "usgs_resampHeadwallSWIR.hdr"  # 481 USGS mineral spectra


class SceneSkipped(Exception):
    """Raised by a scene whose input data is not present."""


# --------------------------------------------------------------------------
# Harness
# --------------------------------------------------------------------------


def _shrink(path: Path) -> None:
    """Palette-quantise a screenshot before it lands in the repository.

    A Qt window over imagery keeps ~256 colours without visible loss at the
    sizes these figures are displayed at, and roughly halves the file. Skipped
    silently if Pillow is unavailable or the result is not actually smaller.
    """
    try:
        from PIL import Image
    except ImportError:
        return
    original = path.stat().st_size
    tmp = path.with_name("_q_" + path.name)
    try:
        img = Image.open(path).convert("RGB")
        img.quantize(colors=256).save(tmp, "PNG", optimize=True, compress_level=9)
        if tmp.stat().st_size < original:
            tmp.replace(path)
        else:
            tmp.unlink()
    except Exception:
        if tmp.exists():
            tmp.unlink()


class Shoot:
    """A live WISER instance plus the helpers a scene needs."""

    def __init__(self, size=(1400, 900)):
        self.tm = WiserTestModel(use_gui=True)
        self.win = self.tm.main_window
        self.win.resize(*size)
        self.state = self.tm.app_state
        self.services = self.tm.app_services

        # WiserTestModel.run() spins the event loop and then calls
        # QApplication.quit(). In Qt 6 that closes every top-level window, and
        # DataVisualizerApp.closeEvent tears down AppServices -- including the
        # storage client every background analysis needs. A scene that ran the
        # event loop once could therefore no longer submit a task. Swap in a
        # plain QMainWindow.closeEvent for the duration of the scene: the close
        # is still accepted (so quit() completes and exec_() returns), but the
        # services stay alive.
        self._shooting = True
        self._real_close_event = type(self.win).closeEvent

        def guarded_close_event(event, _self=self):
            if _self._shooting:
                QMainWindow.closeEvent(_self.win, event)
                return
            _self._real_close_event(_self.win, event)

        self.win.closeEvent = guarded_close_event
        self.pump()

    # -- event loop --------------------------------------------------------

    def pump(self, rounds: int = 12):
        """Let Qt catch up: repaint, deliver posted events, run pending timers."""
        for _ in range(rounds):
            QApplication.processEvents()
        self.tm.run()
        for _ in range(rounds):
            QApplication.processEvents()

    def soft_pump(self, rounds: int = 25):
        """Deliver events WITHOUT spinning the event loop.

        ``WiserTestModel.run()`` ends with ``QApplication.quit()``, which closes
        every top-level window -- fatal for a modeless dialog created with
        ``WA_DeleteOnClose``. Use this while a dialog is on screen.
        """
        for _ in range(rounds):
            QApplication.processEvents()
            time.sleep(0.01)

    def wait_for_datasets(self, target: int, timeout_s: float = 240.0) -> None:
        """Wait until *target* datasets exist, so a background task can land.

        Uses ``soft_pump`` only: ``pump`` ends in ``QApplication.quit()``, which
        closes every top-level window -- including result windows the task just
        opened, such as the PCA scree plot.

        Raises ``TimeoutError`` if the task has not landed within *timeout_s*.
        """
        deadline = time.time() + timeout_s
        while time.time() < deadline:
            if len(self.state.get_datasets()) >= target:
                self.soft_pump()
                return
            self.soft_pump(10)
        raise TimeoutError(f"timed out waiting for {target} datasets (have {len(self.state.get_datasets())})")

    def close(self):
        self._shooting = False
        try:
            self.tm.close_app()
        except RuntimeError:
            pass
        # WiserTestModel.__del__ calls close_app() again at collection time, by
        # which point the C++ window is gone and shiboken raises. Neutralise it
        # so the script exits without a spurious traceback.
        self.tm.close_app = lambda: None

    # -- data --------------------------------------------------------------

    def open(self, path: Path):
        self.state.open_file(str(path))
        self.pump()
        return self.state.get_datasets()[-1]

    # -- capture -----------------------------------------------------------

    def shot(self, name: str, widget=None, frame=None):
        # soft_pump, not pump: pump() ends in QApplication.quit(), which closes
        # (and deleteLater()s) any result window we are about to photograph.
        OUT.mkdir(parents=True, exist_ok=True)
        self.soft_pump()
        # Dock panes only claim their space once the window is about to be
        # painted, so a region framed earlier would be framed against the wrong
        # viewport. Do it here, with the geometry the grab will actually use.
        target = widget if widget is not None else self.win
        if frame is not None:
            # The first grab of a scene is what forces the docks to claim their
            # space; throw one away so the framing below sees the final layout.
            target.grab()
            self.soft_pump()
            self.frame_region(*frame)
            self.soft_pump()
        path = OUT / f"{name}.png"
        target.grab().save(str(path))
        _shrink(path)
        print(f"  -> {path.name}")

    def dialog_shot(self, name: str, dialog: QDialog, size: Optional[tuple] = None):
        """Show a dialog modelessly, grab it, close it."""
        dialog.setModal(False)
        if size:
            dialog.resize(*size)
        dialog.show()
        self.soft_pump()
        self.shot(name, dialog)
        dialog.close()
        self.pump()

    def find_dialog(self, class_name: str):
        """Locate a modeless dialog by class name, wherever Qt parented it.

        Dialogs opened by the app often carry ``WA_DeleteOnClose``; clear it on
        the way out so a later event-loop spin cannot delete the widget we are
        about to photograph. Raises ``LookupError`` if no such dialog exists.
        """
        candidates = QApplication.topLevelWidgets() + self.win.findChildren(QDialog)
        found = [w for w in candidates if type(w).__name__ == class_name]
        found.sort(key=lambda w: not w.isVisible())
        if not found:
            raise LookupError(f"no {class_name} dialog is open")
        widget = found[0]
        widget.setAttribute(Qt.WA_DeleteOnClose, False)
        return widget

    # -- view control ------------------------------------------------------

    def shoot_spectrum_plot(self, name: str, size=(1050, 620), x_range=None, y_range=None):
        """Float the spectrum plot's dock so band detail is legible, then grab it.

        *x_range* / *y_range* pin the axes, which the plot's own settings dialog
        also exposes. Needed wherever unreliable channels at a detector edge
        would otherwise drive the autoscale (CRISM past ~2.6 um, for one).
        """
        plot = self.win._spectrum_plot
        if x_range is not None:
            plot.set_x_autorange(False)
            plot.set_x_range(x_range)
        if y_range is not None:
            plot.set_y_autorange(False)
            plot.set_y_range(y_range)
        self.soft_pump()
        dock = plot.parentWidget()
        while dock is not None and not hasattr(dock, "setFloating"):
            dock = dock.parentWidget()
        if dock is None:
            self.shot(name, plot)
            return
        dock.setFloating(True)
        dock.resize(*size)
        self.soft_pump()
        self.shot(name, dock)

    def collect_pixels(self, pixels):
        """Click each (label, (x, y), colour) pixel and collect its spectrum."""
        for label, (x, y), colour in pixels:
            self.tm.click_raster_coord_main_view_rv((0, 0), (x, y))
            self.pump()
            active = self.state.get_active_spectrum()
            if active is not None:
                active.set_name(label)
                active.set_color(colour)
            self.tm.collect_active_spectrum()
            self.pump()

    def show_all_panes(self):
        self.tm.click_spectrum_plot_display_toggle()
        self.tm.click_zoom_pane_display_toggle()
        self.tm.click_dataset_info_display_toggle()
        self.pump()

    def fit(self):
        self.tm.click_zoom_to_fit()
        self.pump()

    def main_pane(self):
        return self.win._main_view

    def rv(self, pos=(0, 0)):
        return self.tm.get_main_view_rv(pos)

    def display(self, dataset, bands=None, colormap=None, pos=(0, 0)):
        """Show *dataset* in the main view, optionally setting bands/colormap."""
        self.main_pane().show_dataset(dataset, rasterview_pos=pos)
        self.pump()
        if bands is not None:
            self.main_pane().set_display_bands(dataset.get_id(), bands, colormap=colormap)
            self.pump()
        self.fit()

    def open_netcdf(self, path, subdataset=None, name=None):
        """Open one subdataset of a netCDF file, skipping the chooser dialog.

        ``ApplicationState.open_file`` puts up ``SubdatasetFileOpenerDialog``
        for a file with several subdatasets, and that dialog is modal, so a
        script has nothing to click. Load the implementation directly instead,
        which is the same path the storage client uses.
        """
        from wiser.raster.dataset import RasterDataSet
        from wiser.raster.dataset_impl import NetCDF_GDALRasterDataImpl

        impls = NetCDF_GDALRasterDataImpl.try_load_file(
            str(path), subdataset_name=subdataset, interactive=False
        )
        if not impls:
            raise SceneSkipped(f"no subdataset loaded from {path.name}")
        dataset = RasterDataSet(impls[0])
        if not dataset.get_name():
            dataset.set_name(name or path.stem[:40])
        self.state.add_dataset(dataset)
        self.pump()
        return dataset

    def frame_region(self, x0, y0, x1, y1, pos=(0, 0)):
        """Zoom and scroll the main view so the raster box (x0,y0)-(x1,y1) fills it.

        Orthocorrected flight lines carry wide no-data margins; framing the part
        that carries data beats fitting the whole array into the figure. Call it
        via ``shot(..., frame=BOX)`` so it runs against the final layout.
        """
        rv = self.rv(pos)
        viewport = rv._scroll_area.viewport()
        w, h = viewport.width(), viewport.height()
        scale = min(w / max(x1 - x0, 1), h / max(y1 - y0, 1))
        rv.scale_image(scale)
        # The scroll area only recomputes its scrollbar ranges once the rescaled
        # pixmap is in place; setting a value before that clamps it to zero.
        self.pump()
        # Offscreen, the scroll area does not get the resize event that would
        # refresh its scrollbar ranges, so they still describe the previous
        # scale and any value we set is clamped. Set the range from the pixmap
        # we just produced, then scroll.
        sa = rv._scroll_area
        sa.horizontalScrollBar().setRange(0, max(0, sa.widget().width() - w))
        sa.verticalScrollBar().setRange(0, max(0, sa.widget().height() - h))
        cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
        rv.set_scrollbar_state((int(cx * scale - w / 2), int(cy * scale - h / 2)))
        self.soft_pump()
        if os.environ.get("WISER_FIGURE_DEBUG"):
            vr = rv.get_visible_region()
            print(
                f"    frame_region: viewport {w}x{h} scale {scale:.3f} "
                f"visible=({vr.x()},{vr.y()},{vr.width()},{vr.height()})"
            )

    def stretch_2_5(self):
        """Apply a 2.5% linear stretch through the real stretch-builder path.

        Reopening the dialog after the view's band count has changed raises
        ``IndexError`` inside ``StretchBuilderDialog.show()``, which indexes
        ``stretches[0..2]`` unconditionally in its RGB branch. Order scenes so
        that does not happen; the error propagates and fails the scene if it does.
        """
        self.main_pane()._on_stretch_builder(rasterview_pos=(0, 0))
        self.pump()
        self.tm.click_stretch_linear_2_5()
        self.pump()
        self.tm.close_stretch_builder()
        self.pump()

    def stretch_decorrelation(self):
        """Apply a decorrelation stretch, the RGB-only option in the same dialog.

        Raw SWIR composites are nearly grey because neighbouring bands are so
        strongly correlated; this rotates the display bands onto their principal
        axes and stretches those, which is what makes mineral zoning visible.
        """
        try:
            self.main_pane()._on_stretch_builder(rasterview_pos=(0, 0))
            self.pump()
            self.tm.get_stretch_config((0, 0))._ui.rb_stretch_decorrelation.click()
            self.pump()
            self.tm.close_stretch_builder()
            self.pump()
        except IndexError:
            print("  !! stretch builder raised IndexError -- figure left unstretched")


SCENES: Dict[str, Callable[[], None]] = {}


def scene(name: str):
    def wrap(fn):
        SCENES[name] = fn
        return fn

    return wrap


# --------------------------------------------------------------------------
# Tutorial 1 - First Look (bundled)
# --------------------------------------------------------------------------


@scene("first_look")
def first_look():
    from wiser.gui.band_chooser import BandChooserDialog

    s = Shoot()
    s.shot("t1_empty")

    s.open(CAMPUS)
    s.fit()
    s.shot("t1_loaded")

    # A reader reaches Step 2 at 100%: opening a file does not zoom it to fit.
    # The Zoom pane takes four times the main window's zoom when it is first
    # shown inside a visible window, and pump() ends in QApplication.quit(),
    # which hides the main window, so show it again before the pane toggles.
    s.main_pane()._act_zoom_to_actual.trigger()
    s.pump()
    s.win.show()
    s.soft_pump()
    s.show_all_panes()
    s.fit()
    s.win.show()
    s.shot("t1_all_panes")

    rv = s.rv()
    dlg = BandChooserDialog(s.state, rv.get_raster_data(), rv.get_display_bands(), colormap=None)
    s.dialog_shot("t1_band_chooser", dlg)

    s.main_pane()._on_stretch_builder(rasterview_pos=(0, 0))
    s.pump()
    sb = s.tm.get_stretch_builder()
    s.shot("t1_stretch_default", sb)
    s.tm.click_stretch_linear_2_5()
    s.pump()
    s.shot("t1_stretch_2p5", sb)
    s.shot("t1_stretch_applied")
    s.tm.close_stretch_builder()

    ds = s.state.get_datasets()[-1]
    s.display(ds, bands=(3,), colormap="viridis")
    s.shot("t1_colormap_nir")

    s.close()


@scene("toolbar")
def toolbar():
    """Tutorial 1: the main toolbar with every button numbered.

    Grabs the toolbar strip from a live window and marks each button with a
    numbered callout; the tutorial lists the buttons by tooltip in the same
    order. Button positions and labels are read from the real QActions, so the
    figure cannot drift from the UI. The numbered list is printed on every run
    for checking against the tutorial text.
    """
    from PIL import Image, ImageDraw, ImageFont

    s = Shoot()
    s.open(CAMPUS)
    s.show_all_panes()
    s.fit()
    s.soft_pump()

    win = s.win
    mv = win._main_view
    # Widgets added with QToolBar.addWidget() whose tooltip is empty or too
    # verbose to serve as a name.
    special = {
        id(mv._cbox_zoom): "Zoom level",
        id(mv._cbox_current_roi): "Current ROI",
    }

    entries = []  # (center_x, label), in left-to-right order
    strip_bottom = 0
    for tb in (win._main_toolbar, win._image_toolbar):
        strip_bottom = max(strip_bottom, tb.mapTo(win, QPoint(0, tb.height())).y())
        for act in tb.actions():
            if act.isSeparator():
                continue
            # isVisible() is False under the offscreen platform even for
            # widgets the grab renders, so filter on geometry alone.
            w = tb.widgetForAction(act)
            if w is None or w.width() <= 0:
                continue
            label = special.get(id(w)) or act.toolTip() or w.toolTip() or type(w).__name__
            center = w.mapTo(win, QPoint(w.width() // 2, 0)).x()
            entries.append((center, label))
    entries.sort()

    print("  toolbar buttons, left to right:")
    for i, (_, label) in enumerate(entries, start=1):
        print(f"    {i:2d}. {label}")

    OUT.mkdir(parents=True, exist_ok=True)
    raw = OUT / "_t1_toolbar_raw.png"
    win.grab().save(str(raw))

    img = Image.open(raw).convert("RGB")
    ratio = img.width / win.width()  # device-pixel ratio of the grab
    right = min(win.width(), int(entries[-1][0]) + 40)
    strip = img.crop((0, 0, int(right * ratio), int((strip_bottom - 1) * ratio)))
    scale = 2
    strip = strip.resize((strip.width * scale, strip.height * scale), Image.NEAREST)

    radius = 22
    band_height = 2 * (2 * radius + 10) + 8
    canvas = Image.new("RGB", (strip.width, strip.height + band_height), "#ffffff")
    canvas.paste(strip, (0, 0))
    draw = ImageDraw.Draw(canvas)

    font = None
    for name in ("Arial Bold.ttf", "DejaVuSans-Bold.ttf", "Arial.ttf"):
        try:
            font = ImageFont.truetype(name, 28)
            break
        except OSError:
            continue
    if font is None:
        font = ImageFont.load_default()

    # Alternate between two rows whenever adjacent markers would collide.
    k = ratio * scale
    prev_x, prev_row = -1e9, 1
    bottom = strip.height
    for i, (cx, _) in enumerate(entries, start=1):
        x = cx * k
        row = 0 if x - prev_x >= 2 * radius + 6 else 1 - prev_row
        prev_x, prev_row = x, row
        cy = strip.height + 6 + radius + row * (2 * radius + 10)
        bottom = max(bottom, cy + radius + 6)
        draw.line([(x, strip.height - 2), (x, cy - radius)], fill="#555555", width=2)
        draw.ellipse(
            [x - radius, cy - radius, x + radius, cy + radius],
            fill="#1f3a93",
            outline="#1f3a93",
        )
        draw.text((x, cy), str(i), fill="#ffffff", font=font, anchor="mm")

    path = OUT / "t1_toolbar_annotated.png"
    canvas = canvas.crop((0, 0, canvas.width, bottom))
    canvas.save(path, "PNG", optimize=True)
    raw.unlink()
    _shrink(path)
    print(f"  -> {path.name}")

    s.close()


@scene("cir")
def cir():
    """Tutorial 1: the colour-infrared composite (R=NIR, G=red, B=green)."""
    s = Shoot()
    ds = s.open(CAMPUS)
    s.show_all_panes()
    s.fit()
    s.display(ds, bands=(3, 2, 1))
    s.stretch_2_5()
    s.shot("t1_cir_composite")
    s.close()


# --------------------------------------------------------------------------
# Navigation Basics (bundled)
# --------------------------------------------------------------------------

NAVY = "#1f3a93"
ORANGE = "#e8590c"


def _font(size: int):
    from PIL import ImageFont

    for name in ("Arial Bold.ttf", "DejaVuSans-Bold.ttf", "Arial.ttf"):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            continue
    return ImageFont.load_default()


def _tag(draw, xy, text, font, fill=NAVY):
    """Draw *text* in white on a filled box whose top-left corner is *xy*."""
    x0, y0, x1, y1 = draw.textbbox(xy, text, font=font)
    draw.rectangle([x0 - 8, y0 - 6, x1 + 8, y1 + 6], fill=fill)
    draw.text(xy, text, fill="#ffffff", font=font)


def _hang_labels(img, marks, font_size, above=False, highlight=()):
    """Return *img* with a name hung off each control in *marks*.

    *marks* is a list of ``((x0, y0, x1, y1), label)`` boxes in image pixels,
    sorted left to right. Leader lines run from each control into a white band
    below (or above) the image, one row per control, with the rightmost control
    on the row nearest the image; every label then sits to the right of its own
    line and clear of the others. Labels in *highlight* are drawn in orange and
    their controls boxed.
    """
    from PIL import Image, ImageDraw

    font = _font(font_size)
    row_h = font_size + 14
    band = len(marks) * row_h + 10
    probe = ImageDraw.Draw(img)
    width = max(
        [img.width]
        + [int((b[0] + b[2]) / 2) + 14 + int(probe.textlength(label, font=font)) for b, label in marks]
    )
    canvas = Image.new("RGB", (width, img.height + band), "#ffffff")
    top = band if above else 0
    canvas.paste(img, (0, top))
    draw = ImageDraw.Draw(canvas)
    for i, ((x0, y0, x1, y1), label) in enumerate(marks):
        colour = ORANGE if label in highlight else NAVY
        row = len(marks) - 1 - i
        x = (x0 + x1) / 2
        if above:
            edge, y = top + y0, band - 10 - row * row_h - row_h / 2
        else:
            edge, y = top + y1, img.height + 10 + row * row_h + row_h / 2
        if label in highlight:
            draw.rounded_rectangle(
                [x0 - 4, top + y0 - 4, x1 + 4, top + y1 + 4], radius=6, outline=ORANGE, width=4
            )
        draw.line([(x, edge), (x, y), (x + 8, y)], fill=colour, width=3)
        draw.text((x + 14, y), label, fill=colour, font=font, anchor="lm")
    return canvas


def _save_annotated(canvas, name: str) -> None:
    path = OUT / f"{name}.png"
    canvas.save(path, "PNG", optimize=True)
    _shrink(path)
    print(f"  -> {path.name}")


def _grab_image(widget):
    """Grab *widget* into a PIL image; returns ``(image, device_pixel_ratio)``."""
    from PIL import Image

    OUT.mkdir(parents=True, exist_ok=True)
    raw = OUT / "_nav_raw.png"
    widget.grab().save(str(raw))
    img = Image.open(raw).convert("RGB")
    raw.unlink()
    return img, img.width / widget.width()


def _box(widget, ancestor, ratio):
    """*widget*'s rectangle in *ancestor*'s grab, in image pixels."""
    tl = widget.mapTo(ancestor, QPoint(0, 0))
    return tuple(int(v * ratio) for v in (tl.x(), tl.y(), tl.x() + widget.width(), tl.y() + widget.height()))


def _dock_of(widget):
    while widget is not None and not hasattr(widget, "setFloating"):
        widget = widget.parentWidget()
    return widget


@scene("navigation")
def navigation():
    """Navigation Basics: the panes, the zoom controls and a split main window."""
    from PIL import ImageDraw

    s = Shoot()
    s.open(CAMPUS)
    s.fit()
    # pump() ends in QApplication.quit(), which hides the main window. The Zoom
    # pane takes its initial zoom (four times the main window's) only when it
    # is first shown inside a visible window, and the main window outlines the
    # Zoom pane's view only while the pane is visible, so show the window again
    # before the pane toggles and before the grab.
    s.win.show()
    s.soft_pump()
    s.show_all_panes()
    s.fit()
    s.tm.click_raster_coord_main_view_rv((0, 0), (60, 60))
    s.pump()
    s.win.show()
    s.soft_pump()

    win = s.win
    win.grab()
    s.soft_pump()
    img, ratio = _grab_image(win)
    draw = ImageDraw.Draw(img)
    font = _font(int(20 * ratio))
    panes = [
        (win._main_view, "Main window"),
        (_dock_of(win._context_pane), "Context"),
        (_dock_of(win._zoom_pane), "Zoom"),
        (_dock_of(win._spectrum_plot), "Spectrum Plot"),
        (_dock_of(win._dataset_info), "Dataset Info"),
    ]
    for widget, label in panes:
        x0, y0, x1, y1 = _box(widget, win, ratio)
        draw.rectangle([x0 + 1, y0 + 1, x1 - 2, y1 - 2], outline=NAVY, width=int(3 * ratio))
        _tag(draw, (x0 + int(40 * ratio), y1 - int(50 * ratio)), label, font)
    _save_annotated(img, "nav_panes")

    mv = win._main_view
    zoom_group = [
        (mv._act_zoom_in, "Zoom in"),
        (mv._act_zoom_out, "Zoom out"),
        (mv._act_zoom_to_actual, "Zoom to actual size"),
        (mv._act_zoom_to_fit, "Zoom to fit"),
        (mv._act_cbox_zoom, "Zoom percentage box"),
    ]
    img, ratio = _grab_image(win)
    toolbars = (win._main_toolbar, win._image_toolbar)
    boxes = [
        (_box(next(filter(None, (tb.widgetForAction(act) for tb in toolbars))), win, ratio), label)
        for act, label in zoom_group
    ]
    left, top = boxes[0][0][0] - int(12 * ratio), boxes[0][0][1] - int(3 * ratio)
    right, bottom = boxes[-1][0][2] + int(12 * ratio), boxes[-1][0][3] + int(3 * ratio)
    strip = img.crop((left, top, right, bottom))
    scale = 2
    strip = strip.resize((strip.width * scale, strip.height * scale))
    marks = [(tuple((v - o) * scale for v, o in zip(b, (left, top, left, top))), label) for b, label in boxes]
    _save_annotated(_hang_labels(strip, marks, font_size=26), "nav_zoom_toolbar")
    s.close()

    s = Shoot()
    ds = s.open(CAMPUS)
    s.tm.set_main_view_layout((1, 2))
    s.pump()
    for pos in ((0, 0), (0, 1)):
        s.main_pane().show_dataset(ds, rasterview_pos=pos)
    s.pump()
    win = s.win
    win.grab()
    s.soft_pump()
    s.frame_region(5, 10, 55, 90, pos=(0, 0))
    s.frame_region(85, 70, 145, 145, pos=(0, 1))
    # The test model's click bypasses the mouse press that makes a panel active.
    s.tm.click_raster_coord_main_view_rv((0, 1), (115, 110))
    s.main_pane()._set_active_rasterview(s.rv((0, 1)))
    s.pump()
    s.soft_pump()
    img, ratio = _grab_image(win)
    draw = ImageDraw.Draw(img)
    x0, y0, x1, y1 = _box(s.rv((0, 1)), win, ratio)
    _tag(draw, (x0 + int(30 * ratio), y1 - int(60 * ratio)), "Active panel", font)
    x0, y0, x1, y1 = _box(_dock_of(win._context_pane), win, ratio)
    _tag(draw, (x0 + int(20 * ratio), y1 - int(60 * ratio)), "Viewport boxes", font)
    _save_annotated(img, "nav_split_active")
    s.close()

    s = Shoot()
    ds = s.open(CAMPUS)
    s.tm.set_main_view_layout((1, 2))
    s.pump()
    for pos in ((0, 0), (0, 1)):
        s.main_pane().show_dataset(ds, rasterview_pos=pos)
    s.pump()

    def choose_cir_for_this_panel_only():
        dlg = s.find_dialog("BandChooserDialog")
        dlg._ui.rbtn_rgb.setChecked(True)
        for cbox, band in zip(
            (dlg._ui.cbox_red_band, dlg._ui.cbox_green_band, dlg._ui.cbox_blue_band), (3, 2, 1)
        ):
            cbox.setCurrentIndex(band)
        dlg._ui.chk_apply_globally.setChecked(False)
        dlg.accept()

    # The panel's Band chooser runs the dialog with exec_(); fill it in and
    # accept it from inside that modal loop.
    QTimer.singleShot(0, choose_cir_for_this_panel_only)
    s.main_pane()._on_band_chooser(rasterview_pos=(0, 1))
    s.pump()
    for pos in ((0, 0), (0, 1)):
        print(f"    panel {pos}: bands {s.rv(pos).get_display_bands()}")
    win = s.win
    win.grab()
    s.soft_pump()
    for pos in ((0, 1), (0, 0)):
        s.main_pane()._set_active_rasterview(s.rv(pos))
        s.fit()
    s.shot("nav_split_bands")
    s.close()


def hover_main_view(s: Shoot, raster_xy) -> None:
    """Move the mouse, with no button held, over raster pixel *raster_xy* of the main view."""
    from PySide6.QtCore import QEvent, QPointF
    from PySide6.QtGui import QMouseEvent

    rv = s.rv()
    scale = rv.get_scale()
    pos = QPointF((raster_xy[0] + 0.5) * scale, (raster_xy[1] + 0.5) * scale)
    event = QMouseEvent(QEvent.MouseMove, pos, pos, Qt.NoButton, Qt.NoButton, Qt.NoModifier)
    rv._image_widget.mouseMoveEvent(event)


@scene("pixel_cursor")
def pixel_cursor():
    """Navigation Basics: the Row and column pixel cursor on a selected pixel, with the mouse over another."""
    s = Shoot()
    s.open(CAMPUS)
    s.state.set_config("raster.pixel_cursor_type", "ROW_COLUMN")
    s.fit()
    # Show the window before the panes toggle and before the grab, so the Zoom
    # pane takes its initial zoom (see the navigation scene).
    s.win.show()
    s.soft_pump()
    s.show_all_panes()
    s.fit()
    s.tm.click_raster_coord_main_view_rv((0, 0), (60, 60))
    s.pump()
    s.win.show()
    s.soft_pump()
    hover_main_view(s, (95, 100))
    s.shot("nav_row_column")
    s.close()


# --------------------------------------------------------------------------
# Getting Started tutorials (bundled fixtures)
# --------------------------------------------------------------------------


@scene("spectra")
def spectra():
    """Tutorial 2: clicking pixels, collecting spectra, importing a library."""
    s = Shoot()
    s.open(CUBE)
    s.show_all_panes()
    s.fit()

    s.tm.click_raster_coord_main_view_rv((0, 0), (1, 1))
    s.pump()
    s.shot("t2_one_spectrum")

    for (x, y), colour in [((1, 1), "#1a9850"), ((3, 4), "#b2182b"), ((5, 2), "#2166ac")]:
        s.tm.click_raster_coord_main_view_rv((0, 0), (x, y))
        s.pump()
        active = s.state.get_active_spectrum()
        if active is not None:
            active.set_color(colour)
        s.tm.collect_active_spectrum()
        s.pump()
    s.shot("t2_collected")

    s.tm.import_spectral_library(str(USGS_LIB))
    s.pump()
    s.shot("t2_library")

    s.close()


@scene("rois")
def rois():
    """Tutorial 3: three land-cover ROIs and their mean spectra."""
    from wiser.raster.roi import RegionOfInterest
    from wiser.raster.selection import RectangleSelection

    s = Shoot()
    s.open(CAMPUS)
    s.show_all_panes()
    s.fit()

    plan = [
        ("Tree canopy", "#22aa22", [((104, 118), (122, 138)), ((68, 20), (80, 34))]),
        ("Building roof", "#ee3333", [((16, 26), (44, 46))]),
        ("Parking lot", "#3399ff", [((52, 40), (68, 74))]),
    ]
    made = []
    for name, colour, boxes in plan:
        roi = RegionOfInterest(name=name, color=colour)
        for (x1, y1), (x2, y2) in boxes:
            roi.add_selection(RectangleSelection(QPoint(x1, y1), QPoint(x2, y2)))
        s.state.add_roi(roi, make_name_unique=True)
        made.append(roi)
    s.pump()
    s.main_pane().update_all_rasterviews()
    s.pump()
    s.shot("t3_rois_drawn")

    rv = s.rv()
    for roi in made:
        s.main_pane()._on_show_roi_avg_spectrum(roi=roi, rasterview=rv)
        s.pump()
        s.tm.collect_active_spectrum()
        s.pump()
    s.shot("t3_roi_spectra", s.win._spectrum_plot)

    s.close()


@scene("bandmath")
def bandmath():
    """Tutorial 4: NDVI over the bundled campus scene."""
    from functools import partial

    from wiser import bandmath as bm
    from wiser.bandmath.utils import bandmath_success_callback
    from wiser.gui.bandmath_dialog import BandMathDialog

    s = Shoot()
    ds = s.open(CAMPUS)
    s.show_all_panes()
    s.fit()

    dlg = BandMathDialog(s.state)
    dlg.resize(940, 660)
    dlg.show()
    s.soft_pump()
    dlg._ui.ledit_expression.setText("(nir - red) / (nir + red)")
    dlg._analyze_expr()
    s.soft_pump()
    for row in range(dlg._ui.tbl_variables.rowCount()):
        name = dlg._ui.tbl_variables.item(row, 0).text()
        chooser = dlg._ui.tbl_variables.cellWidget(row, 2)
        if name in {"nir": 3, "red": 2} and hasattr(chooser, "band_chooser"):
            chooser.band_chooser.setCurrentIndex({"nir": 3, "red": 2}[name])
    dlg._ui.ledit_result_name.setText("NDVI")
    s.soft_pump()
    s.shot("t4_bandmath_dialog", dlg)

    expression = dlg.get_expression()
    expr_info = dlg.get_expression_info()
    variables = dlg.get_variable_bindings()
    dlg.close()
    s.pump()

    before = len(s.state.get_datasets())
    bm.start_bandmath_evaluation(
        bandmath_expr=expression,
        expr_info=expr_info,
        result_name="NDVI",
        cache=s.state.get_cache(),
        variables=variables,
        app_state=s.state,
        succeeded_callback=partial(
            bandmath_success_callback,
            s.win,
            s.state,
            expression=expression,
            batch_enabled=False,
            load_into_wiser=True,
        ),
    )
    s.wait_for_datasets(before + 1, timeout_s=300)
    ndvi = s.state.get_datasets()[-1]
    s.display(ndvi, bands=(0,), colormap="RdYlGn")
    s.stretch_2_5()
    s.shot("t4_ndvi")

    s.tm.set_main_view_layout((1, 2))
    s.pump()
    s.main_pane().show_dataset(ds, rasterview_pos=(0, 0))
    s.main_pane().show_dataset(ndvi, rasterview_pos=(0, 1))
    s.pump()
    s.main_pane().set_display_bands(ndvi.get_id(), (0,), colormap="RdYlGn")
    s.pump()
    s.fit()
    s.shot("t4_ndvi_vs_rgb")

    s.close()


@scene("kmeans")
def kmeans():
    """Tutorial 5b: K-means over the bundled campus scene."""
    s = Shoot()
    ds = s.open(CAMPUS)
    s.show_all_panes()
    s.fit()

    s.win.show_kmeans_dialog()
    dlg = s.win._kmeans_dialog
    dlg.select_dataset(ds.get_id())
    dlg._ui.ledit_k_clusters.setText("5")
    s.soft_pump()
    s.shot("t5_kmeans_dialog", dlg)
    dlg._ui.btn_advanced_options.click()
    dlg._ui.ledit_seed.setText("42")
    s.soft_pump()
    s.shot("t5_kmeans_advanced", dlg)

    before = len(s.state.get_datasets())
    dlg.perform_kmeans()
    s.wait_for_datasets(before + 1, timeout_s=600)
    # Two clicks, not one:  View Centroids opens a run-history table, and
    # the View button on a row is what plots the centroid spectra.  The
    # plot is registered in _generic_spectrum_plots rather than in
    # _matplotlib_display_widgets.
    dlg._on_view_centroids()
    s.soft_pump()
    history = dlg._centroids_dialog
    records = history._history.get_records()
    history._on_view_clicked(records[-1].run_id)
    s.soft_pump()
    (plot,) = s.state._generic_spectrum_plots
    plot.resize(900, 620)
    s.soft_pump()
    s.shot("t5_kmeans_centroids", plot)
    history.close()
    dlg.close()

    labels = s.state.get_datasets()[-1]
    s.display(labels, bands=(0,), colormap="tab10")
    s.shot("t5_kmeans_labels")

    s.close()


@scene("scatter")
def scatter():
    """Tutorial 5a: feature space on the bundled campus scene."""
    s = Shoot(size=(1500, 950))
    ds = s.open(CAMPUS)
    s.show_all_panes()
    s.fit()

    s.tm.open_interactive_scatter_plot_context_menu()
    s.soft_pump()
    dlg = s.main_pane()._interactive_scatter_plot_dialog
    dlg.resize(900, 820)
    s.soft_pump()
    s.shot("t8_scatter_empty", dlg)

    s.tm.set_interactive_scatter_x_axis_dataset(ds.get_id())
    s.tm.set_interactive_scatter_y_axis_dataset(ds.get_id())
    s.tm.set_interactive_scatter_render_dataset(ds.get_id())
    s.tm.set_interactive_scatter_x_band(2)
    s.tm.set_interactive_scatter_y_band(3)
    s.soft_pump()
    s.tm.click_create_scatter_plot()
    deadline = time.time() + 180
    while dlg.get_xy() is None:
        if time.time() > deadline:
            raise TimeoutError("scatter plot produced no points within 180 s")
        s.soft_pump(10)
    s.soft_pump(40)
    s.shot("t8_scatter_plot", dlg)

    # Navigation Basics: the plot toolbar, named, with Pan and Zoom picked out.
    dlg._canvas.draw()
    s.soft_pump()
    img, ratio = _grab_image(dlg)
    tb = dlg._navi_toolbar
    marks = [
        (_box(tb.widgetForAction(act), dlg, ratio), act.text())
        for act in tb.actions()
        if act.text() and tb.widgetForAction(act) is not None
    ]
    marks.sort()
    canvas = _hang_labels(img, marks, font_size=int(17 * ratio), above=True, highlight=("Pan", "Zoom"))
    _save_annotated(canvas, "nav_scatter_toolbar")

    s.tm.create_polygon_in_interactive_scatter_plot([(0.02, 0.22), (0.14, 0.55), (0.22, 0.55), (0.10, 0.20)])
    s.soft_pump(40)
    s.shot("t8_scatter_selection", dlg)
    s.shot("t8_scatter_highlight")
    dlg.close()
    s.close()


@scene("mnf")
def mnf():
    """Tutorial 6: the MNF dialog, set to the campus scene."""
    s = Shoot()
    s.open(CAMPUS)
    s.show_all_panes()
    s.fit()
    s.win.show_mnf_dialog()
    s.soft_pump()
    dlg = s.find_dialog("MinimumNoiseFractionDialog")
    combo = dlg._ui.comboBox
    combo.setCurrentIndex(combo.findText(CAMPUS.stem))
    s.soft_pump()
    s.shot("t6_mnf_dialog", dlg)
    dlg.close()
    s.close()


@scene("pca_dialog")
def pca_dialog():
    """Tutorial 6: the PCA dialog on the campus scene."""
    s = Shoot()
    s.open(CAMPUS)
    s.show_all_panes()
    s.fit()
    s.win.show_pca_dialog()
    s.soft_pump()
    s.shot("t6_pca_dialog", s.win._pca_plugin._dialog)
    s.win._pca_plugin._dialog.close()
    s.close()


# Tutorial 7, Step 1: three pixels collected as the MTMF target and endmembers.
SWIR_PIXELS = [
    ("Pixel A", (3, 3), "#1f77b4"),
    ("Pixel B", (10, 12), "#d62728"),
    ("Pixel C", (17, 18), "#2ca02c"),
]


def configure_spectral_tool(s: Shoot, dlg, dataset) -> None:
    """Set a SAM/SFF dialog up as Tutorial 7 instructs.

    Image Cube target, 1308-1454 nm, and the Headwall library added in place of
    the bundled USGS library.
    """
    ui = dlg._ui
    ui.SelectTargetData.setCurrentText("Image Cube")
    s.soft_pump()
    combo = ui.SelectTargetData_2
    combo.setCurrentIndex(combo.findText(dataset.get_name()))
    ui.lineEdit.setText("1308")
    ui.lineEdit_2.setText("1454")
    for row in dlg._lib_rows:
        row["checkbox"].setChecked(False)
    dlg.addLibraryRow()
    row = dlg._lib_rows[-1]
    row["checkbox"].setText(USGS_LIB.name)
    row["checkbox"].setChecked(True)
    row["path"] = str(USGS_LIB)
    s.soft_pump()


@scene("detection")
def detection():
    """Tutorial 7: the four matching and unmixing dialogs, set up as the steps say."""
    from wiser.gui.mtmf import NoiseMethodType

    s = Shoot()
    ds = s.open(SWIR)
    s.show_all_panes()
    s.fit()
    s.collect_pixels(SWIR_PIXELS)

    s.win.show_spectral_angle_mapper_dialog()
    s.soft_pump()
    dlg = s.find_dialog("SAMTool")
    dlg.resize(1000, 720)
    configure_spectral_tool(s, dlg, ds)
    s.shot("t7_sam_dialog", dlg)
    dlg.close()

    s.win.show_spectral_feature_fitting_dialog()
    s.soft_pump()
    dlg = s.find_dialog("SFFTool")
    dlg.resize(1000, 720)
    configure_spectral_tool(s, dlg, ds)
    s.shot("t7_sff_dialog", dlg)
    dlg.close()

    s.win.show_mtmf_dialog()
    s.soft_pump()
    ui = s.win._mtmf_dialog._ui
    ui.cbox_noise_method_type.setCurrentIndex(
        ui.cbox_noise_method_type.findData(NoiseMethodType.IMAGE_CUBE_BASED)
    )
    s.soft_pump()
    ui.cbox_input.setCurrentIndex(ui.cbox_input.findText(ds.get_name()))
    ui.cbox_target.setCurrentIndex(ui.cbox_target.findText(SWIR_PIXELS[0][0]))
    s.soft_pump()
    s.shot("t7_mtmf_dialog", s.win._mtmf_dialog)
    s.win._mtmf_dialog.close()

    s.win.show_linear_unmixing_dialog()
    s.soft_pump()
    s.shot("t7_unmix_dialog", s.win._linear_unmixing_dialog)
    s.win._linear_unmixing_dialog.close()

    s.close()


@scene("filters")
def filters():
    """Filters reference page: the Savitzky-Golay and smoothing dialogs."""
    from wiser.bandmath.types import VariableType
    from wiser.gui.sav_golay import SavGolayDialog
    from wiser.gui.smooth_filter import SmoothingFilterDialog, SmoothingFilterKind

    s = Shoot()
    ds = s.open(CUBE)
    s.show_all_panes()
    s.fit()

    # MainView opens both with exec_(), which would block the script; build the
    # same dialogs with the same arguments and show them modelessly.
    s.dialog_shot(
        "t9_savgol_dialog",
        SavGolayDialog(
            app_state=s.state,
            app_services=s.services,
            target_type=VariableType.IMAGE_CUBE_DATASET,
            target_id=int(ds.get_id()),
        ),
    )
    s.dialog_shot(
        "t9_smooth_dialog",
        SmoothingFilterDialog(
            app_state=s.state,
            app_services=s.services,
            filter_kind=SmoothingFilterKind.GAUSSIAN,
            target_dataset_id=ds.get_id(),
        ),
    )

    s.close()


# Named by appearance in the image, not by any spectral identification: four
# bands cannot identify a material.  Each sits in a locally uniform patch, and
# the three span the scene's brightness range, which the earlier picks did not.
BOARD_PIXELS = [
    ("Component body", (81, 24), "#1a1a1a"),
    ("Board substrate", (97, 127), "#1a9850"),
    ("Bright pad", (58, 73), "#b2182b"),
]


@scene("board")
def board():
    """Tutorial 8: the bundled circuit-board scene."""
    s = Shoot()
    s.open(BOARD)
    s.show_all_panes()
    s.fit()
    s.stretch_2_5()
    s.shot("t8_board_rgb")

    s.collect_pixels(BOARD_PIXELS)
    # Wavelengths are micrometers here, which is the point of the fixture.
    s.shoot_spectrum_plot("t8_board_spectra", size=(1100, 560), x_range=(0.48, 1.26), y_range=(0.08, 0.92))
    s.close()


def main():
    global OUT
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--only", action="append", help="scene name (repeatable)")
    ap.add_argument("--list", action="store_true", help="list scene names and exit")
    ap.add_argument(
        "--out",
        type=Path,
        default=OUT,
        help="absolute directory to write figures to (default: source/_static/tutorials/)",
    )
    args = ap.parse_args()

    # The module chdirs into src/ on import, so a relative path would not mean
    # what the caller typed.
    if not args.out.is_absolute():
        ap.error("--out must be an absolute path")
    OUT = args.out

    if args.list:
        for name in SCENES:
            print(name)
        return

    names = args.only or list(SCENES)
    failed, skipped = [], []
    for name in names:
        print(f"[{name}]")
        try:
            SCENES[name]()
        except SceneSkipped as exc:
            print(f"  ~~ skipped: {exc}")
            skipped.append(name)
        except Exception:
            traceback.print_exc()
            failed.append(name)

    if skipped:
        print(f"\nskipped (data not present): {', '.join(skipped)}")
    if failed:
        print(f"\nFAILED: {', '.join(failed)}")
        sys.exit(1)


if __name__ == "__main__":
    # macOS and Windows spawn worker processes by re-importing __main__; without
    # this guard WISER's scheduler pool re-runs the whole script in every child.
    multiprocessing.freeze_support()
    main()
