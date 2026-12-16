import logging
import math
import os
import sys

from typing import Any, Dict, List, Optional, Tuple

from PySide6.QtCore import *
from PySide6.QtGui import *
from PySide6.QtWidgets import *

from astropy import units as u

from .generated.import_spectra_text_ui import Ui_ImportSpectraTextDialog

from wiser.raster import spectra_export

logger = logging.getLogger(__name__)


def avg_occurrences_per_line(lines, ch):
    """
    This helper function computes the average number of times the specified
    character appears in the lines of the input.  It is used to guess the
    delimiter of the input text.
    """
    total = 0
    num_lines = 0
    for line in lines:
        total += line.count(ch)
        num_lines += 1
    return total / num_lines


class ImportSpectraTextDialog(QDialog):
    """
    This dialog provides configuration options for the spectrum plot component,
    and for spectrum collection.
    """

    def __init__(self, filepath: str, parent=None):
        super().__init__(parent=parent)
        self._ui = Ui_ImportSpectraTextDialog()
        self._ui.setupUi(self)

        self._filepath = filepath
        self._spectra_text: List[str] = spectra_export.read_spectra_text_lines(filepath)

        self._spectra: Optional[List[Spectrum]] = None

        # Configure the UI widgets

        self._ui.cbox_delimiter.addItem(self.tr("Tab"), "\t")
        self._ui.cbox_delimiter.addItem(self.tr("Comma"), ",")
        self._ui.cbox_delimiter.addItem(self.tr("Space"), " ")
        self._ui.cbox_delimiter.addItem(self.tr("Whitespace (runs of spaces or tabs)"), None)

        self._ui.cbox_wavelength_units.addItem(self.tr("No units"), None)
        self._ui.cbox_wavelength_units.addItem(self.tr("Meters"), "m")
        self._ui.cbox_wavelength_units.addItem(self.tr("Centimeters"), "cm")
        self._ui.cbox_wavelength_units.addItem(self.tr("Millimeters"), "mm")
        self._ui.cbox_wavelength_units.addItem(self.tr("Micrometers"), "um")
        self._ui.cbox_wavelength_units.addItem(self.tr("Nanometers"), "nm")
        self._ui.cbox_wavelength_units.addItem(self.tr("Angstroms"), "angstroms")
        self._ui.cbox_wavelength_units.addItem(self.tr("Wavenumber"), "wavenumber")
        self._ui.cbox_wavelength_units.addItem(self.tr("MHz"), "mhz")
        self._ui.cbox_wavelength_units.addItem(self.tr("GHz"), "ghz")

        self._ui.rb_wavelengths_none.setChecked(True)

        # Hook up event-handlers

        self._ui.cbox_delimiter.activated.connect(lambda s: self.on_delimiter_changed())
        self._ui.ckbox_header_row.clicked.connect(lambda checked=False: self.update_results())

        self._ui.rb_wavelengths_1st_col.clicked.connect(lambda checked=False: self.update_results())
        self._ui.rb_wavelengths_odd_cols.clicked.connect(lambda checked=False: self.update_results())
        self._ui.rb_wavelengths_none.clicked.connect(lambda checked=False: self.update_results())

        self._ui.cbox_wavelength_units.activated.connect(lambda s: self.update_results())

        # Make some initial guesses

        self.guess_delimiter()
        self.guess_has_header()
        self.update_results()

    def guess_delimiter(self):
        """
        Select the delimiter that splits the text into a table of numbers.  When
        no delimiter does, the selection is left unchanged and the results pane
        reports why the text cannot be parsed.
        """
        try:
            delim = spectra_export.detect_text_delimiter(self._spectra_text)
        except ValueError:
            return
        self.set_delimiter(delim)

    def on_delimiter_changed(self):
        self.guess_has_header()
        self.update_results()

    def set_delimiter(self, delim):
        # findData() cannot match the whitespace item, whose data is None.
        for index in range(self._ui.cbox_delimiter.count()):
            if self._ui.cbox_delimiter.itemData(index) == delim:
                self._ui.cbox_delimiter.setCurrentIndex(index)
                return
        raise ValueError(f'"{delim}" is not in the delimiter-checkbox')

    def guess_has_header(self):
        """
        This function takes the current delimiter and guesses whether or not
        the input data has a header row or not:  the line directly above the
        table of numbers is the header row when it has at least as many columns
        as the first data row.  Lines above the header row are not parsed.
        When the text cannot be parsed with the current delimiter, the guesses
        are left unchanged and the results pane reports why.
        """
        delim = self._ui.cbox_delimiter.currentData()
        try:
            header_index = spectra_export.guess_text_header_row(self._spectra_text, delim)
        except ValueError:
            return

        has_header = header_index is not None
        parts = spectra_export.split_text_row(self._spectra_text[header_index], delim) if has_header else []

        self._ui.ckbox_header_row.setChecked(has_header)

        # If we have a header row and certain columns have "wavelength" at the
        # start of the name, we can make more guesses about the file format.
        if has_header and len(parts) > 0:
            # See how many parts of the header start with the word "wavelength".
            # This generates an array of bool values.
            wavelength_parts = [p.lower().startswith("wavelength") for p in parts]

            if len(wavelength_parts) % 2 == 0 and sum(wavelength_parts) == len(wavelength_parts) // 2:
                # There are an even number of columns, and the odd columns all
                # start with "wavelength", so guess "odd-column wavelengths"
                self._ui.rb_wavelengths_odd_cols.setChecked(True)

            elif len(parts) > 1 and wavelength_parts[0]:
                # Seems like the first column may be wavelengths
                self._ui.rb_wavelengths_1st_col.setChecked(True)

            else:
                # No wavelength columns, I guess
                self._ui.rb_wavelengths_none.setChecked(True)

    def update_results(self):
        """
        This method attempts to parse the input text into spectra based on the
        current configuration.  If a failure occurs, the method outputs the
        failure into the results window.  If the spectra parse successfully,
        the number, names, band-counts and wavelength ranges of the spectra are
        output into the results window.  The OK button is enabled only while
        the current configuration parses.

        Wavelength columns need a unit, chosen in the dialog or read from a
        WISER-style "Wavelength (unit)" header; without one the configuration
        is reported as a failure, because the wavelength values would be
        discarded.
        """
        self._ui.txtedit_results.clear()
        self._spectra = None

        # Get out all the config so we can try parsing the data with it.
        delim = self._ui.cbox_delimiter.currentData()
        has_header = self._ui.ckbox_header_row.isChecked()

        wavelength_cols = spectra_export.WavelengthCols.NO_WAVELENGTHS

        if self._ui.rb_wavelengths_1st_col.isChecked():
            wavelength_cols = spectra_export.WavelengthCols.FIRST_COL

        elif self._ui.rb_wavelengths_odd_cols.isChecked():
            wavelength_cols = spectra_export.WavelengthCols.ODD_COLS

        wavelength_units = self._ui.cbox_wavelength_units.currentData()

        try:
            spectra = spectra_export.import_spectra_text(
                self._spectra_text,
                delim=delim,
                has_header=has_header,
                source_name=os.path.basename(self._filepath),
                wavelength_cols=wavelength_cols,
                wavelength_unit=wavelength_units,
            )

            if wavelength_cols != spectra_export.WavelengthCols.NO_WAVELENGTHS and not all(
                s.num_bands() == 0 or s.has_wavelengths() for s in spectra
            ):
                raise ValueError('The wavelength units are not known.  Choose them under "Wavelength units".')

            msg = self.tr("Successfully parsed text into {0} spectra:")
            msg = msg.format(len(spectra))

            msg += "<ul>"
            for s in spectra:
                if s.num_bands() == 0:
                    s_msg = self.tr('<li>"{0}" (0 bands)</li>').format(s.get_name())
                elif s.has_wavelengths():
                    wls = s.get_wavelengths()
                    s_msg = self.tr('<li>"{0}" ({1} bands, {2:g}-{3:g} {4})</li>')
                    s_msg = s_msg.format(
                        s.get_name(), s.num_bands(), wls[0].value, wls[-1].value, wls[0].unit.to_string()
                    )
                else:
                    s_msg = self.tr('<li>"{0}" ({1} bands, no wavelengths)</li>')
                    s_msg = s_msg.format(s.get_name(), s.num_bands())
                msg += s_msg
            msg += "</ul>"

            self._spectra = spectra

        except Exception as e:
            # The failure is shown in the results pane; parse errors while the
            # user is dialing in the configuration are expected, so keep the
            # console quiet and record the traceback at debug level only.
            logger.debug("Could not parse text into spectra", exc_info=True)

            msg = self.tr(
                '<p style="color:red">ERROR:  Could not parse text into spectra.</p><p>Reason:  {0}</p>'
            )
            msg = msg.format(str(e))

        self._ui.txtedit_results.setHtml(msg)
        self._ui.buttonBox.button(QDialogButtonBox.Ok).setEnabled(self._spectra is not None)

    def get_spectra(self):
        return self._spectra
