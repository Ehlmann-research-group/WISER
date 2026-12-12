"""Regression tests for importing/exporting spectra as delimited text.

These tests capture three defects reported by WISER users around the
"Import Spectra from Text" dialog and the spectrum-export feature:

1.  Trailing delimiters on *data rows only* (a common artifact of Excel's
    "Save As -> Tab delimited (.txt)") make every data row have one more
    column than the header, so parsing aborts with a "Line N has X columns,
    but first line has Y columns" error even though the data is fine.

2.  Trailing delimiters on *every* row (header included) are consistent, so
    parsing "succeeds" -- but the extra empty trailing columns are imported as
    phantom, empty spectra.  A file with 3 real spectra plus a run of trailing
    tabs imports as many more (the user's report: 3 spectra read as 22).

3.  Spectra exported by WISER (``export_spectrum_list``, which writes
    wavelength/value column pairs) cannot be re-imported with the matching
    "odd columns specify wavelength values" option: the importer crashes with
    an ``IndexError`` because it mis-indexes the header names.

Each test asserts the *desired* behavior, so it currently fails (red) and
should pass once the corresponding bug is fixed.
"""

import os
import tempfile
import unittest

import numpy as np
import pytest
from astropy import units as u

import tests.context  # noqa: F401 -- adds src/ to sys.path

from wiser.raster.spectra_export import (
    WavelengthCols,
    detect_text_delimiter,
    find_text_table,
    guess_text_header_row,
    import_spectra_text,
    import_spectra_textfile,
    export_spectrum_list,
    read_spectra_text_lines,
)
from wiser.raster.spectrum import NumPyArraySpectrum

pytestmark = [
    pytest.mark.unit,
    pytest.mark.regression,
]


class TestTrailingDelimiterImport(unittest.TestCase):
    """Bugs 1 & 2: trailing delimiters left behind by Excel text exports."""

    def test_trailing_delimiter_on_data_rows_is_tolerated(self):
        """Bug 1: header has no trailing tab but every data row does (the
        ``Muscovite_test.txt`` case).  The trailing empty column should be
        ignored, not treated as a fatal column-count mismatch."""
        # Header: 3 columns, no trailing tab.  Data rows: 3 values + trailing
        # tab -> would split into 4 columns.
        lines = [
            "WVS\tMUSC_SC\tMUSC\n",
            "0.3\t6.4616\t0.32308\t\n",
            "0.305\t6.646\t0.3323\t\n",
            "0.31\t6.794\t0.3397\t\n",
        ]

        spectra = import_spectra_text(
            lines,
            delim="\t",
            has_header=True,
            wavelength_cols=WavelengthCols.FIRST_COL,
        )

        # First column is the wavelength, so we expect the two named spectra.
        self.assertEqual([s.get_name() for s in spectra], ["MUSC_SC", "MUSC"])
        self.assertEqual([s.num_bands() for s in spectra], [3, 3])
        np.testing.assert_allclose(spectra[0].get_spectrum(), [6.4616, 6.646, 6.794])
        np.testing.assert_allclose(spectra[1].get_spectrum(), [0.32308, 0.3323, 0.3397])

    def test_trailing_delimiters_on_all_rows_do_not_create_phantom_spectra(self):
        """Bug 2: every row (header included) ends in a run of trailing tabs
        (the ``C1 Samples`` case where 3 spectra were read as 22).  The empty
        trailing columns must not become empty spectra."""
        # Four real columns (wavelength + 3 spectra), then four trailing tabs.
        trailing = "\t\t\t\t"
        lines = [
            "Wavelength_um\tARKSAW_18_G\tARKSAW_15_TS\tARKSAW_17_M" + trailing + "\n",
            "0.3466\t26.5672\t19.726\t27.2727" + trailing + "\n",
            "0.3482\t26.9417\t19.3805\t27.3134" + trailing + "\n",
        ]

        spectra = import_spectra_text(
            lines,
            delim="\t",
            has_header=True,
            wavelength_cols=WavelengthCols.FIRST_COL,
        )

        # Exactly the three real spectra -- no empty-named phantoms.
        self.assertEqual(
            [s.get_name() for s in spectra],
            ["ARKSAW_18_G", "ARKSAW_15_TS", "ARKSAW_17_M"],
        )
        self.assertTrue(all(s.get_name() for s in spectra), "no spectrum should be unnamed")
        self.assertTrue(all(s.num_bands() == 2 for s in spectra))

    def test_ragged_trailing_delimiters_are_tolerated(self):
        """Bug 1/2 variant: Excel does not always emit the *same* number of
        trailing tabs on every line -- the header and each data row can carry a
        different-length run (here 4, 1, 3, 4, 2).  After stripping trailing
        empties every row should normalize to the four real columns, yielding
        the three real spectra with no phantom or truncated ones."""
        lines = [
            "Wavelength_um\tARKSAW_18_G\tARKSAW_15_TS\tARKSAW_17_M\t\t\t\t\n",  # 4 trailing
            "0.3466\t26.5672\t19.726\t27.2727\t\n",  # 1 trailing
            "0.3482\t26.9417\t19.3805\t27.3134\t\t\t\n",  # 3 trailing
            "0.3498\t26.8571\t19.6957\t27.2464\t\t\t\t\n",  # 4 trailing
            "0.3514\t26.682\t19.7034\t27.0283\t\t\n",  # 2 trailing
        ]

        spectra = import_spectra_text(
            lines,
            delim="\t",
            has_header=True,
            wavelength_cols=WavelengthCols.FIRST_COL,
        )

        self.assertEqual(
            [s.get_name() for s in spectra],
            ["ARKSAW_18_G", "ARKSAW_15_TS", "ARKSAW_17_M"],
        )
        self.assertTrue(all(s.get_name() for s in spectra), "no spectrum should be unnamed")
        # All four data rows survive for every real spectrum.
        self.assertTrue(all(s.num_bands() == 4 for s in spectra))
        np.testing.assert_allclose(spectra[0].get_spectrum(), [26.5672, 26.9417, 26.8571, 26.682])
        np.testing.assert_allclose(spectra[2].get_spectrum(), [27.2727, 27.3134, 27.2464, 27.0283])

    def test_variable_length_spectra_with_trailing_padding(self):
        """Variable-length spectra AND ragtag trailing padding at once.

        The file holds three spectra of different lengths (A: 5 values, B: 3,
        C: 2) sharing one wavelength column.  A shorter spectrum signals its end
        with an empty value *within* the real columns, so those in-width blanks
        must be preserved.  On top of that, every row carries a different number
        of trailing tabs that correspond to no spectrum at all -- pure padding
        that must be stripped.  Both behaviors have to hold simultaneously: strip
        the blanks beyond the four real columns, keep the blanks inside them.
        """
        # Four real columns: WVS + A + B + C.  Empty A/B/C cells mark a spectrum
        # as finished; the tabs appended after column C are padding only.
        lines = [
            "WVS\tA\tB\tC\t\t\n",  # header + 2 padding tabs
            "0.3\t1\t2\t3\t\t\t\n",  # all present + 3 padding tabs
            "0.4\t4\t5\t6\n",  # all present, no padding
            "0.5\t7\t8\t\t\t\t\t\n",  # C ends here + 4 padding tabs
            "0.6\t9\t\t\t\n",  # B ends here (C already ended) + 1 padding tab
            "0.7\t11\t\t\t\t\t\t\n",  # only A remains + 5 padding tabs
        ]

        spectra = import_spectra_text(
            lines,
            delim="\t",
            has_header=True,
            wavelength_cols=WavelengthCols.FIRST_COL,
        )

        # The padding never becomes a spectrum: exactly the three real ones.
        self.assertEqual([s.get_name() for s in spectra], ["A", "B", "C"])
        # Each spectrum keeps only the values it actually had; the in-width
        # blanks correctly truncated the shorter ones.
        self.assertEqual([s.num_bands() for s in spectra], [5, 3, 2])
        np.testing.assert_allclose(spectra[0].get_spectrum(), [1, 4, 7, 9, 11])
        np.testing.assert_allclose(spectra[1].get_spectrum(), [2, 5, 8])
        np.testing.assert_allclose(spectra[2].get_spectrum(), [3, 6])

    def test_comma_delimited_trailing_padding_is_stripped(self):
        """The comma-delimited flavor of the Excel export (the exact example
        from issue #725): every row carries a long run of trailing commas that
        must not become phantom spectra."""
        trailing = "," * 19
        lines = [
            "Wavelength_um,ARKSAW_18_G,ARKSAW_15_TS,ARKSAW_17_M" + trailing + "\n",
            "0.3466,26.5672,19.726,27.2727" + trailing + "\n",
            "0.3482,26.9417,19.3805,27.3134" + trailing + "\n",
            "0.3498,26.8571,19.6957,27.2464" + trailing + "\n",
            "0.3514,26.682,19.7034,27.0283" + trailing + "\n",
            "0.353,27.1622,19.7531,27.6606" + trailing + "\n",
        ]

        spectra = import_spectra_text(
            lines,
            delim=",",
            has_header=True,
            wavelength_cols=WavelengthCols.FIRST_COL,
        )

        self.assertEqual(
            [s.get_name() for s in spectra],
            ["ARKSAW_18_G", "ARKSAW_15_TS", "ARKSAW_17_M"],
        )
        self.assertTrue(all(s.num_bands() == 5 for s in spectra))
        np.testing.assert_allclose(spectra[0].get_spectrum(), [26.5672, 26.9417, 26.8571, 26.682, 27.1622])

    def test_stray_value_in_padding_region_is_an_error(self):
        """A value sitting in the padding region (beyond the real columns) is
        not padding -- the row genuinely has more columns than the header, and
        the import must reject it rather than silently dropping the value.
        The error names the stray value and its column, since post-stripping
        column counts would not match what the user sees in their file."""
        lines = [
            "Wavelength_um,ARKSAW_18_G,ARKSAW_15_TS,ARKSAW_17_M,,,\n",
            "0.3466,26.5672,19.726,27.2727,,,\n",
            "0.3482,26.9417,19.3805,27.3134,,3.14,\n",
        ]

        with self.assertRaisesRegex(ValueError, r"'3\.14'.*column 6"):
            import_spectra_text(
                lines,
                delim=",",
                has_header=True,
                wavelength_cols=WavelengthCols.FIRST_COL,
            )

    def test_header_only_column_is_kept_as_empty_spectrum(self):
        """A column that has a header name but no values is a real (if empty)
        spectrum, not padding: the name is within the real column count, so the
        spectrum is kept with zero bands."""
        lines = [
            "Wavelength_um,ARKSAW_18_G,EMPTY_SAMPLE,,\n",
            "0.3466,26.5672,,,\n",
            "0.3482,26.9417,,,\n",
        ]

        spectra = import_spectra_text(
            lines,
            delim=",",
            has_header=True,
            wavelength_cols=WavelengthCols.FIRST_COL,
        )

        self.assertEqual([s.get_name() for s in spectra], ["ARKSAW_18_G", "EMPTY_SAMPLE"])
        self.assertEqual([s.num_bands() for s in spectra], [2, 0])


class TestExportImportRoundTrip(unittest.TestCase):
    """Bug 3: spectra exported by WISER should be re-importable."""

    def test_exported_spectra_can_be_reimported(self):
        """``export_spectrum_list`` writes (wavelength, value) column pairs.
        Re-importing with ``ODD_COLS`` (what the dialog auto-selects for these
        files) should recover the original spectra."""
        wavelengths = [0.5 * u.um, 0.6 * u.um, 0.7 * u.um]
        src = [
            NumPyArraySpectrum(np.array([0.1, 0.2, 0.3]), name="specA", wavelengths=wavelengths),
            NumPyArraySpectrum(np.array([0.4, 0.5, 0.6]), name="specB", wavelengths=wavelengths),
        ]

        fd, path = tempfile.mkstemp(suffix=".txt")
        os.close(fd)
        try:
            export_spectrum_list(path, src)

            imported = import_spectra_textfile(
                path,
                delim="\t",
                has_header=True,
                wavelength_cols=WavelengthCols.ODD_COLS,
            )
        finally:
            os.remove(path)

        self.assertEqual([s.get_name() for s in imported], ["specA", "specB"])
        np.testing.assert_allclose(imported[0].get_spectrum(), [0.1, 0.2, 0.3])
        np.testing.assert_allclose(imported[1].get_spectrum(), [0.4, 0.5, 0.6])

        # Wavelengths should survive the round trip too.
        for spec in imported:
            values = [w.to(u.um).value for w in spec.get_wavelengths()]
            np.testing.assert_allclose(values, [0.5, 0.6, 0.7])

    def test_spectra_of_different_lengths_round_trip_without_fake_values(self):
        """Issue #42: the rows past the end of a shorter spectrum are written
        as blank fields, so re-importing recovers each spectrum's own bands
        and adds no fake values."""
        src = [
            NumPyArraySpectrum(
                np.array([0.1, 0.2, 0.3, 0.4]),
                name="long",
                wavelengths=[500, 600, 700, 800] * u.nm,
            ),
            NumPyArraySpectrum(np.array([0.5, np.nan]), name="short", wavelengths=[1000, 2000] * u.nm),
        ]

        fd, path = tempfile.mkstemp(suffix=".txt")
        os.close(fd)
        try:
            export_spectrum_list(path, src)
            with open(path) as f:
                rows = f.read().splitlines()

            imported = import_spectra_textfile(
                path,
                delim="\t",
                has_header=True,
                wavelength_cols=WavelengthCols.ODD_COLS,
            )
        finally:
            os.remove(path)

        self.assertEqual(rows[3:], ["700.0\t0.3\t\t", "800.0\t0.4\t\t"])
        self.assertEqual([s.num_bands() for s in imported], [4, 2])
        np.testing.assert_allclose(imported[0].get_spectrum(), [0.1, 0.2, 0.3, 0.4])
        np.testing.assert_allclose(imported[1].get_spectrum(), [0.5, np.nan])
        values = [w.to(u.nm).value for w in imported[1].get_wavelengths()]
        np.testing.assert_allclose(values, [1000, 2000])


TEST_SPECTRA_DIR = os.path.join(os.path.dirname(__file__), "..", "test_utils", "test_spectra")

# Synthetic models of ASD ViewSpecPro ASCII exports (issue #930), not instrument
# output:  CRLF endings, 2151 bands at 350-2500 nm, a ``Wavelength`` column title
# row.  The ``header`` files carry a 19-line metadata block and a blank line
# above the column titles; the ``multi`` file has three spectrum columns.
ASD_HEADER_TAB = os.path.join(TEST_SPECTRA_DIR, "asd_viewspecpro_header_tab_crlf.txt")
ASD_HEADER_COMMA = os.path.join(TEST_SPECTRA_DIR, "asd_viewspecpro_header_comma_crlf.txt")
ASD_MULTI_TAB = os.path.join(TEST_SPECTRA_DIR, "asd_viewspecpro_multi_tab_crlf.txt")


def _read_raw_lines(path):
    """Read a fixture keeping its CRLF line endings."""
    with open(path, newline="") as f:
        return f.readlines()


class TestAsdViewSpecProImport(unittest.TestCase):
    """Issue #930: ASD ViewSpecPro exports with a metadata block above the
    table, and with a delimiter other than tab."""

    def _assert_asd_spectrum(self, spectrum, name):
        self.assertEqual(spectrum.get_name(), name)
        self.assertEqual(spectrum.num_bands(), 2151)
        values = [w.to(u.nm).value for w in spectrum.get_wavelengths()]
        self.assertEqual((values[0], values[-1]), (350.0, 2500.0))

    def test_metadata_block_is_skipped_tab(self):
        spectra = import_spectra_textfile(
            ASD_HEADER_TAB, delim="\t", wavelength_cols=WavelengthCols.FIRST_COL, wavelength_unit="nm"
        )
        self.assertEqual(len(spectra), 1)
        self._assert_asd_spectrum(spectra[0], "lab1_00000.asd")

    def test_metadata_block_is_skipped_comma(self):
        spectra = import_spectra_textfile(
            ASD_HEADER_COMMA, delim=",", wavelength_cols=WavelengthCols.FIRST_COL, wavelength_unit="nm"
        )
        self.assertEqual(len(spectra), 1)
        self._assert_asd_spectrum(spectra[0], "lab1_00000.asd")

    def test_multi_spectrum_export_imports_each_column(self):
        spectra = import_spectra_textfile(
            ASD_MULTI_TAB, delim="\t", wavelength_cols=WavelengthCols.FIRST_COL, wavelength_unit="nm"
        )
        self.assertEqual(len(spectra), 3)
        for i, spectrum in enumerate(spectra):
            self._assert_asd_spectrum(spectrum, f"lab1_0000{i}.asd")
        self.assertFalse(np.allclose(spectra[0].get_spectrum(), spectra[2].get_spectrum()))

    def test_crlf_lines_parse_without_carriage_returns(self):
        """Lines handed over with ``\\r\\n`` still intact (not read through
        universal newlines) give clean names and values."""
        spectra = import_spectra_text(
            _read_raw_lines(ASD_HEADER_TAB), delim="\t", wavelength_cols=WavelengthCols.FIRST_COL
        )
        self.assertEqual(spectra[0].get_name(), "lab1_00000.asd")
        self.assertEqual(spectra[0].num_bands(), 2151)

    def test_header_row_is_located_below_metadata(self):
        lines = _read_raw_lines(ASD_HEADER_COMMA)
        header, first, end = find_text_table(lines, ",", has_header=True)
        self.assertEqual(lines[header].rstrip("\r\n"), "Wavelength,lab1_00000.asd")
        self.assertEqual((first, end), (header + 1, len(lines)))
        self.assertEqual(guess_text_header_row(lines, ","), header)

    def test_metadata_line_is_not_guessed_as_header_row(self):
        """Without a column-title row, the metadata line above the data has
        fewer columns than the data and is not taken as the header row."""
        lines = ["Spectrum file is reflectance data\n", "350\t0.1\n", "351\t0.2\n"]
        self.assertIsNone(guess_text_header_row(lines, "\t"))

    def test_delimiter_is_detected(self):
        self.assertEqual(detect_text_delimiter(_read_raw_lines(ASD_HEADER_TAB)), "\t")
        self.assertEqual(detect_text_delimiter(_read_raw_lines(ASD_HEADER_COMMA)), ",")
        self.assertEqual(detect_text_delimiter(_read_raw_lines(ASD_MULTI_TAB)), "\t")
        aligned = ["Wavelength   A      B\n", "350   0.10   0.20\n", "351   0.11   0.21\n"]
        self.assertIsNone(detect_text_delimiter(aligned))

    def test_broken_table_still_selects_its_delimiter(self):
        """One bad line must not hide the delimiter, so the import error names
        the bad line rather than the delimiter."""
        lines = _read_raw_lines(ASD_HEADER_COMMA)
        bad = next(i for i, line in enumerate(lines) if line.startswith("400,"))
        lines[bad] = "400,#N/A\r\n"
        self.assertEqual(detect_text_delimiter(lines), ",")
        with self.assertRaisesRegex(ValueError, rf"Line {bad + 1} \('400,#N/A'\).*between data rows"):
            import_spectra_text(lines, delim=",", wavelength_cols=WavelengthCols.FIRST_COL)

    def test_no_delimiter_yields_a_table_is_an_error(self):
        with self.assertRaisesRegex(ValueError, "No delimiter"):
            detect_text_delimiter(["Wavelength;A\n", "350;0,1\n"])

    def test_whitespace_runs_delimiter(self):
        lines = ["Wavelength   A      B\n", "350   0.10   0.20\n", "351   0.11   0.21\n"]
        spectra = import_spectra_text(lines, delim=None, wavelength_cols=WavelengthCols.FIRST_COL)
        self.assertEqual([s.get_name() for s in spectra], ["A", "B"])
        np.testing.assert_allclose(spectra[1].get_spectrum(), [0.20, 0.21])


class TestTextTableErrors(unittest.TestCase):
    """Issue #930: a file that cannot be parsed names the line and what was
    expected."""

    def test_wrong_delimiter_names_the_line(self):
        lines = _read_raw_lines(ASD_HEADER_COMMA)
        expected = rf"Line {len(lines)} \('2500,.*'\) is not a row of numbers separated by tab"
        with self.assertRaisesRegex(ValueError, expected):
            import_spectra_text(lines, delim="\t", wavelength_cols=WavelengthCols.FIRST_COL)

    def test_non_numeric_line_inside_table_is_not_skipped(self):
        """A broken line inside the table is an error, not a preamble line:
        the data rows above it are never silently dropped."""
        lines = ["Wavelength\tA\n", "350\t0.1\n", "351\tbad\n", "352\t0.3\n"]
        expected = r"Line 3 \('351\\tbad'\).*between data rows \(line 2 and line 4\)"
        with self.assertRaisesRegex(ValueError, expected):
            import_spectra_text(lines, delim="\t", wavelength_cols=WavelengthCols.FIRST_COL)

    def test_blank_line_inside_table_is_an_error(self):
        lines = ["Wavelength\tA\n", "350\t0.1\n", "\n", "352\t0.3\n"]
        with self.assertRaisesRegex(ValueError, r"Line 3 \(''\).*between data rows"):
            import_spectra_text(lines, delim="\t", wavelength_cols=WavelengthCols.FIRST_COL)

    def test_trailing_blank_lines_are_ignored(self):
        lines = ["Wavelength\tA\n", "350\t0.1\n", "351\t0.2\n", "\n", "  \n"]
        spectra = import_spectra_text(lines, delim="\t", wavelength_cols=WavelengthCols.FIRST_COL)
        np.testing.assert_allclose(spectra[0].get_spectrum(), [0.1, 0.2])

    def test_numeric_column_names_on_line_1_are_the_header_row(self):
        lines = ["001\t002\n", "0.1\t0.2\n", "0.3\t0.4\n"]
        spectra = import_spectra_text(
            lines, delim="\t", has_header=True, wavelength_cols=WavelengthCols.NO_WAVELENGTHS
        )
        self.assertEqual([s.get_name() for s in spectra], ["001", "002"])
        np.testing.assert_allclose(spectra[1].get_spectrum(), [0.2, 0.4])

    def test_bad_first_data_row_is_not_taken_as_the_header_row(self):
        """A non-numeric value in the first data row must not turn that row
        into the header row, which would drop the real header and a band."""
        lines = ["Wavelength\tA\n", "350\tbad\n", "351\t0.2\n", "352\t0.3\n"]
        with self.assertRaisesRegex(ValueError, r"Line 2 \('350\\tbad'\) starts with a number"):
            import_spectra_text(lines, delim="\t", has_header=True, wavelength_cols=WavelengthCols.FIRST_COL)

    def test_delimiter_only_row_inside_table_is_an_error(self):
        lines = ["Wavelength\tA\n", "350\t0.1\n", "\t\t\n", "352\t0.3\n"]
        with self.assertRaisesRegex(ValueError, r"Line 3 \(''\).*between data rows"):
            import_spectra_text(lines, delim="\t", wavelength_cols=WavelengthCols.FIRST_COL)

    def test_blank_line_above_data_is_not_a_header_row(self):
        lines = ["Wavelength\tA\n", "\n", "350\t0.1\n"]
        with self.assertRaisesRegex(ValueError, "Expected the header row on line 2.*line 2 is blank"):
            import_spectra_text(lines, delim="\t", has_header=True, wavelength_cols=WavelengthCols.FIRST_COL)

    def test_too_few_columns_names_the_header_row(self):
        lines = ["Some metadata\n", "Wavelength\n", "350\n"]
        expected = r"Line 2 \(the header row\) has only one column when split on tab"
        with self.assertRaisesRegex(ValueError, expected):
            import_spectra_text(lines, delim="\t", has_header=True, wavelength_cols=WavelengthCols.FIRST_COL)

    def test_short_row_names_the_line_and_the_header_row(self):
        lines = ["Meta\n", "Wavelength\tA\n", "350\t0.1\n", "351\n"]
        expected = r"Line 4 has only 1 columns, but line 2 \(the header row\) has 2"
        with self.assertRaisesRegex(ValueError, expected):
            import_spectra_text(lines, delim="\t", has_header=True, wavelength_cols=WavelengthCols.FIRST_COL)


class TestImportSpectraTextDialogDefaults(unittest.TestCase):
    """Issue #930: the import dialog's defaults read ASD exports as-is."""

    @classmethod
    def setUpClass(cls):
        from PySide6.QtWidgets import QApplication

        cls.app = QApplication.instance() or QApplication([])

    def _dialog(self, path):
        from wiser.gui.import_spectra_text import ImportSpectraTextDialog

        return ImportSpectraTextDialog(path)

    def _choose(self, combo, data):
        """Select the item holding ``data`` the way a user does, emitting ``activated``."""
        for index in range(combo.count()):
            if combo.itemData(index) == data:
                combo.setCurrentIndex(index)
                combo.activated.emit(index)
                return
        raise ValueError(f"{data!r} is not in the combo box")

    def _ok_enabled(self, dlg):
        from PySide6.QtWidgets import QDialogButtonBox

        return dlg._ui.buttonBox.button(QDialogButtonBox.Ok).isEnabled()

    def _write_temp(self, text):
        fd, path = tempfile.mkstemp(suffix=".txt")
        with os.fdopen(fd, "w") as f:
            f.write(text)
        self.addCleanup(os.remove, path)
        return path

    def test_defaults_import_tab_and_comma_exports(self):
        for path, delim in ((ASD_HEADER_TAB, "\t"), (ASD_HEADER_COMMA, ","), (ASD_MULTI_TAB, "\t")):
            with self.subTest(path=os.path.basename(path)):
                dlg = self._dialog(path)
                self.assertEqual(dlg._ui.cbox_delimiter.currentData(), delim)
                self.assertTrue(dlg._ui.ckbox_header_row.isChecked())
                self.assertFalse(dlg._ui.rb_wavelengths_none.isChecked())

                # An ASD header says "Wavelength" with no unit, so the unit is required.
                self.assertIsNone(dlg.get_spectra())
                self.assertFalse(self._ok_enabled(dlg))
                self.assertIn("wavelength units are not known", dlg._ui.txtedit_results.toPlainText())

                self._choose(dlg._ui.cbox_wavelength_units, "nm")
                self.assertTrue(self._ok_enabled(dlg))
                self.assertIn("2151 bands, 350-2500 nm", dlg._ui.txtedit_results.toPlainText())
                spectra = dlg.get_spectra()
                self.assertIsNotNone(spectra)
                self.assertEqual(len(spectra), 3 if path == ASD_MULTI_TAB else 1)
                self.assertEqual(spectra[0].get_name(), "lab1_00000.asd")
                self.assertEqual(spectra[0].num_bands(), 2151)
                for spectrum in spectra:
                    self.assertTrue(spectrum.has_wavelengths())
                    self.assertEqual(spectrum.get_wavelength_units(), u.nm)
                    wavelengths = spectrum.get_wavelengths()
                    self.assertEqual((wavelengths[0].value, wavelengths[-1].value), (350.0, 2500.0))

    def test_unit_in_header_imports_with_defaults(self):
        path = self._write_temp("Wavelength (nm)\tA\n350\t0.1\n351\t0.2\n")
        dlg = self._dialog(path)
        self.assertTrue(self._ok_enabled(dlg))
        self.assertIn("2 bands, 350-351 nm", dlg._ui.txtedit_results.toPlainText())
        (spectrum,) = dlg.get_spectra()
        self.assertEqual(spectrum.get_wavelength_units(), u.nm)

    def test_empty_spectrum_column_imports_with_a_unit(self):
        path = self._write_temp("Wavelength_um,A,EMPTY,,\n0.3466,26.5,,,\n0.3482,26.9,,,\n")
        dlg = self._dialog(path)
        self._choose(dlg._ui.cbox_wavelength_units, "um")
        self.assertTrue(self._ok_enabled(dlg))
        self.assertIn('"EMPTY" (0 bands)', dlg._ui.txtedit_results.toPlainText())
        self.assertEqual([s.num_bands() for s in dlg.get_spectra()], [2, 0])

    def test_no_wavelength_columns_imports_without_a_unit(self):
        path = self._write_temp("A\tB\n0.1\t0.3\n0.2\t0.4\n")
        dlg = self._dialog(path)
        self.assertTrue(dlg._ui.rb_wavelengths_none.isChecked())
        self.assertTrue(self._ok_enabled(dlg))
        self.assertIn("2 bands, no wavelengths", dlg._ui.txtedit_results.toPlainText())
        self.assertEqual(len(dlg.get_spectra()), 2)

    def test_failed_parse_clears_the_previous_result(self):
        dlg = self._dialog(ASD_HEADER_TAB)
        self._choose(dlg._ui.cbox_wavelength_units, "nm")
        self.assertIsNotNone(dlg.get_spectra())

        self._choose(dlg._ui.cbox_delimiter, ",")
        self.assertIn("ERROR", dlg._ui.txtedit_results.toPlainText())
        self.assertIsNone(dlg.get_spectra())
        self.assertFalse(self._ok_enabled(dlg))

    def test_unparseable_file_disables_ok(self):
        path = self._write_temp("not\na table\n")
        dlg = self._dialog(path)
        self.assertIsNone(dlg.get_spectra())
        self.assertFalse(self._ok_enabled(dlg))

    def test_changing_the_delimiter_guesses_the_header_again(self):
        dlg = self._dialog(ASD_HEADER_TAB)
        dlg._ui.ckbox_header_row.setChecked(False)
        dlg._ui.rb_wavelengths_none.setChecked(True)

        self._choose(dlg._ui.cbox_delimiter, "\t")
        self.assertTrue(dlg._ui.ckbox_header_row.isChecked())
        self.assertFalse(dlg._ui.rb_wavelengths_none.isChecked())

    def test_user_can_choose_whitespace_delimiter(self):
        fd, path = tempfile.mkstemp(suffix=".txt")
        with os.fdopen(fd, "w") as f:
            f.write("Wavelength   A\n350   0.1\n351   0.2\n")
        try:
            dlg = self._dialog(path)
            self.assertIsNone(dlg._ui.cbox_delimiter.currentData())
            dlg.set_delimiter(",")
            self.assertEqual(dlg._ui.cbox_delimiter.currentData(), ",")
            dlg.set_delimiter(None)
            self.assertIsNone(dlg._ui.cbox_delimiter.currentData())
        finally:
            os.remove(path)


class TestSpectraTextEncoding(unittest.TestCase):
    """Issue #930: a text file decodes the same way on every platform, as
    UTF-8 (byte-order mark removed) or else as cp1252."""

    TEXT = "Spectrum saved at 25\u00b0C\r\nWavelength\tsample 45\u00b0\r\n350\t0.1\r\n351\t0.2\r\n"

    def _import(self, data: bytes):
        fd, path = tempfile.mkstemp(suffix=".txt")
        with os.fdopen(fd, "wb") as f:
            f.write(data)
        try:
            return read_spectra_text_lines(path), import_spectra_textfile(
                path, delim="\t", wavelength_cols=WavelengthCols.FIRST_COL
            )
        finally:
            os.remove(path)

    def _assert_decoded(self, lines, spectra):
        self.assertEqual(lines[0], "Spectrum saved at 25\u00b0C\n")
        self.assertEqual(spectra[0].get_name(), "sample 45\u00b0")
        np.testing.assert_allclose(spectra[0].get_spectrum(), [0.1, 0.2])

    def test_utf8(self):
        self._assert_decoded(*self._import(self.TEXT.encode("utf-8")))

    def test_cp1252(self):
        data = self.TEXT.encode("cp1252")
        self.assertIn(b"\xb0", data)
        self._assert_decoded(*self._import(data))

    def test_utf8_byte_order_mark_is_removed(self):
        lines, spectra = self._import(("Wavelength\tA\n350\t0.1\n").encode("utf-8-sig"))
        self.assertEqual(lines[0], "Wavelength\tA\n")
        self.assertEqual(spectra[0].get_name(), "A")

    def test_neither_utf8_nor_cp1252_is_an_error(self):
        with self.assertRaises(UnicodeDecodeError):
            self._import(b"Wavelength\tA\x81\n350\t0.1\n")


if __name__ == "__main__":
    unittest.main()
