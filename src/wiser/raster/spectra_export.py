import enum
import io
import os
import re

from typing import List, Optional, Tuple, Union

import numpy as np
from astropy import units as u

from .dataset import RasterDataSet
from .roi import RegionOfInterest
from .spectrum import Spectrum, NumPyArraySpectrum, get_all_spectra_in_roi
from .utils import (
    get_spectral_unit,
    convert_spectral,
    get_band_values,
    make_spectral_value,
)


class WavelengthCols(enum.Enum):
    NO_WAVELENGTHS = 0

    FIRST_COL = 1

    ODD_COLS = 2


def export_roi_pixel_spectra(
    filename: str,
    dataset: RasterDataSet,
    roi: RegionOfInterest,
    unit: Optional[u.Unit] = None,
):
    """
    Export the spectrum of every point in a given Region of Interest, to a
    tab-delimited text file.  The file format is as follows:

    *   Column 1 is the wavelength (or band index, if the data set doesn't
        specify wavelengths for bands).  The unit to use for the wavelength
        values can be specified as the unit argument.

        The header row will specify whether wavelength or band index is used,
        along with the units the values are stored as.

    *   All subsequent columns contain spectra of pixels in the Region of
        Interest.  The header row specifies the (x, y) coordinate of the
        spectrum in that column, and subsequent rows hold the values.

    All columns are separated with tabs ('\t') and end with newlines ('\n').

    If a given spectrum value is NaN (e.g. because it is the data-ignore value,
    or is from a bad band), the output will contain the string "NaN" for that
    value.
    """

    num_bands = dataset.num_bands()
    has_wavelengths = dataset.has_wavelengths()

    if has_wavelengths:
        # Pull the wavelength values from the dataset, convert them to the
        # requested units (if specified), and extract just the list of values.
        input_bands = [info["wavelength"] for info in dataset.band_list()]

        if unit is None:
            unit = input_bands[0].unit

        output_bands = get_band_values(input_bands, unit)
    else:
        # We don't have wavelength info, so just use band index
        output_bands = range(num_bands)

    all_spectra = get_all_spectra_in_roi(dataset, roi)
    points = [s[0] for s in all_spectra]
    spectra = [s[1] for s in all_spectra]

    # Output the tab-delimited file now
    with open(filename, "w") as f:
        # Output header row

        if has_wavelengths:
            f.write(f"Wavelength ({unit.name})")
        else:
            f.write("Band")

        for p in points:
            f.write(f"\t({p[0]},{p[1]})")

        f.write("\n")

        # Output a data row for each band in the data

        for i in range(num_bands):
            # Band wavelength or index
            f.write(f"{output_bands[i]}")

            # Each pixel's value for the band
            for s in spectra:
                # If the value is NaN, just output nothing
                value = s[i]
                if not np.isnan(value):
                    value = f"{value}"
                else:
                    value = "NaN"

                f.write(f"\t{value}")

            f.write("\n")


def export_spectrum_list(filename: str, spectra: List[Spectrum]):
    """
    Export the specified list of spectra, to a tab-delimited text file.
    The file format is as follows:

    *   The spectrum at index i is written to a pair of columns at indexes
        2*i, 2*i + 1.  The first column is each wavelength value of the
        spectrum (or the band index, if the spectrum doesn't specify wavelengths
        on its bands).  The second column contains the corresponding values.

        Thus the output of N spectra will occupy 2*N columns.

    *   The first header value for each spectrum specifies whether wavelength or
        band index is used, along with the units the values are stored as.

    *   The second header value for each spectrum is the name of the spectrum
        from the GUI.

    *   All subsequent columns contain values from the spectra (wavelengths or
        band indexes, and the corresponding values).  If some spectra have
        fewer values than other spectra, both of a shorter spectrum's fields
        are left blank in the rows past its end; ``import_spectra_text``
        reads a blank value as the end of that spectrum.

    *   NaN values are written as the string "NaN".

    All columns are separated with tabs ('\t') and end with newlines ('\n').

    If a given spectrum value is NaN (e.g. because it is the data-ignore value,
    or is from a bad band), the output will contain the string "NaN" for that
    value.
    """

    # Get the spectrum bands and data for all spectra.

    # This list holds the unit for each spectrum's band values.  If a spectrum
    # doesn't have units for its bands, None is stored.
    spectra_units: List[Optional[u.Unit]] = []

    all_bands: List[List[Union[int, float]]] = []
    all_data: List[np.ndarray] = []

    for s in spectra:
        if s.has_wavelengths():
            # This spectrum has wavelengths with units.
            wavelengths = s.get_wavelengths()
            spectra_units.append(wavelengths[0].unit)
            all_bands.append(get_band_values(s.get_wavelengths()))

        else:
            # This spectrum doesn't have units on its band values.
            spectra_units.append(None)
            all_bands.append(list(range(s.num_bands())))

        data = s.get_spectrum()
        if len(data.shape) > 1:
            # If the spectrum's data is not flat, we don't even know how to
            # interpret this correctly, so just bail.
            raise ValueError(f"Spectrum {s.get_name()} value-array is not flat:  {data.shape}")

        all_data.append(data)

    # What is the longest spectrum we have to output?
    longest = max([d.size for d in all_data])

    # print(f'spectra units:  {spectra_units}')
    # print(f'spectrum bands:  {all_bands}')
    # print(f'spectrum data:  {all_data}')
    # print(f'longest spectrum:  {longest}')

    with open(filename, "w") as f:
        # Write the header out.

        for i in range(len(spectra)):
            if i > 0:
                f.write("\t")

            # Does this spectrum have wavelength or band index?
            if spectra_units[i] is not None:
                f.write(f"Wavelength ({spectra_units[i]})")
            else:
                f.write("Band")

            f.write(f"\t{spectra[i].get_name()}")

        f.write("\n")

        # Write the actual data out.

        for rownum in range(longest):
            for i in range(len(spectra)):
                if i > 0:
                    f.write("\t")

                if rownum < all_data[i].size:
                    value = all_data[i][rownum]
                    if not np.isnan(value):
                        value = f"{value}"
                    else:
                        value = "NaN"

                    f.write(f"{all_bands[i][rownum]}\t{value}")

                else:
                    f.write("\t")

            f.write("\n")


class ImportedSpectrumData:
    def __init__(self, spectrum_name: str, allbands_name: Optional[str]):
        if spectrum_name is None:
            raise ValueError("Spectrum name must be specified")

        self.spectrum_name = spectrum_name
        self.allbands_name = allbands_name

        # Try to get the wavelength unit from the "all-bands name" from any
        # header row.
        self.wavelength_unit = self.get_wavelength_unit()

        self.wavelength_values = []
        self.spectrum_values = []

        self.ignore_value = None
        self.finished = False

    def has_wavelengths(self):
        return self.wavelength_unit is not None

    def get_wavelength_unit(self):
        if self.allbands_name is None:
            return None

        # Try to match the "all-bands name" pattern that WISER outputs.  This is
        # likely not present in other sources of spectral data.
        m = re.fullmatch(r"Wavelength \(([^)]*)\)", self.allbands_name)
        if m:
            return m.group(1).strip()

        return None

    def set_wavelength_unit(self, wavelength_unit):
        if wavelength_unit is not None:
            # Verify that the unit is recognized.  This will throw a ValueError
            # if the unit is unrecognized.
            get_spectral_unit(wavelength_unit)

        self.wavelength_unit = wavelength_unit

    def add_value(self, wavelength_value_str, spectrum_value_str):
        # Wavelength value-string may be None
        if wavelength_value_str:
            wavelength_value_str = wavelength_value_str.strip()

        spectrum_value_str = spectrum_value_str.strip()

        # This is the case when the spectrum doesn't have anymore values in the
        # input file.
        if spectrum_value_str == "":
            self.finished = True
            return

        # If we get here and we have actual values, then that means the data
        # being imported is suspect.
        if self.finished:
            raise ValueError("Spectrum is already finished; it cannot accept new values")

        wl_value = None
        if wavelength_value_str is not None:
            wl_value = float(wavelength_value_str)
            if self.wavelength_unit:
                wl_value = make_spectral_value(wl_value, self.wavelength_unit)

        if spectrum_value_str.lower() == "nan":
            s_value = np.nan
        else:
            s_value = float(spectrum_value_str)
            if self.ignore_value is not None and s_value == self.ignore_value:
                # TODO(donnie) - what to do in this instance?
                return

        self.wavelength_values.append(wl_value)
        self.spectrum_values.append(s_value)

    def spectral_values_as_ndarray(self):
        return np.array(self.spectrum_values)


_DELIMITER_NAMES = {"\t": "tab", ",": "comma", " ": "space", None: "whitespace"}

TEXT_DELIMITER_CANDIDATES = ("\t", ",", None)


def _delimiter_name(delim: Optional[str]) -> str:
    return _DELIMITER_NAMES.get(delim, repr(delim))


def split_text_row(line: str, delim: Optional[str]) -> List[str]:
    """Split one line of delimited text into its fields.

    The line ending (``"\\n"`` or ``"\\r\\n"``) is removed first so it does not
    become part of the final field.

    Args:
        line: A single raw line of input text.
        delim: The field delimiter, or ``None`` to split on runs of whitespace
            (spaces and tabs).  Splitting on whitespace runs never produces
            blank fields.

    Returns:
        The line's fields, in order.
    """
    return line.rstrip("\r\n").split(delim)


def _real_width(parts: List[str]) -> int:
    """Count the columns in a row, ignoring trailing blank fields.

    Tools such as Excel pad rows with empty trailing delimiters when saving
    tab-delimited text (e.g. ``"a\\tb\\t\\t\\t"``).  Those trailing blank
    fields are padding artifacts, not real columns, so they are excluded
    from the count.  Blank fields that are followed by a non-blank field
    are *not* trailing and are therefore still counted.

    Args:
        parts: The fields of a single row, as returned by ``split_text_row``.

    Returns:
        The number of leading fields up to and including the last
        non-blank (non-whitespace-only) field.  Returns ``0`` if every
        field is blank.
    """
    n = len(parts)
    while n > 0 and parts[n - 1].strip() == "":
        n -= 1
    return n


def _is_number(field: str) -> bool:
    try:
        float(field)
    except ValueError:
        return False
    return True


def _is_data_row(parts: List[str]) -> bool:
    """A data row has at least one non-blank field, and every non-blank field
    parses as a number (``nan`` included)."""
    values = [p for p in parts if p.strip() != ""]
    return len(values) > 0 and all(_is_number(p) for p in values)


def find_text_table(
    lines: List[str], delim: Optional[str], has_header: bool
) -> Tuple[Optional[int], int, int]:
    """Locate the table of spectral data within delimited text.

    The data rows are the run of lines at the end of the input (after any
    trailing blank lines) whose fields are all numbers or blank.  When
    ``has_header`` is true, the header row is the line directly above the first
    data row, or line 1 when the numeric run starts there (column names that
    all parse as numbers).  Lines above the table (or above the header row) are a preamble,
    such as the instrument metadata block that ASD ViewSpecPro writes when
    "Print Header Information" is enabled, and are not parsed.

    Args:
        lines: The input text, one string per line.
        delim: The field delimiter, or ``None`` for runs of whitespace.
        has_header: Whether a header row of column names sits directly above
            the first data row.

    Returns:
        ``(header_index, first_data_index, end_index)``, 0-based.  The data rows
        are ``lines[first_data_index:end_index]``; ``header_index`` is ``None``
        when ``has_header`` is false.

    Raises:
        ValueError: If the input has no non-blank lines; if the last non-blank
            line is not a data row (no table at the end of the input, usually
            the wrong delimiter); if a data row appears above the table,
            separated from it by a line that is not a data row (a broken
            table; the error names the breaking line); or if ``has_header`` is
            true and the line above the first data row is blank, or starts
            with a number (a data row with a non-numeric value, which would
            otherwise be taken as the header row).
    """
    end = len(lines)
    while end > 0 and lines[end - 1].strip() == "":
        end -= 1
    if end == 0:
        raise ValueError("Input has no lines to parse.")

    rows = [split_text_row(line, delim) for line in lines[:end]]
    name = _delimiter_name(delim)

    first = end
    while first > 0 and _is_data_row(rows[first - 1]):
        first -= 1

    if first == end:
        raise ValueError(
            f"Line {end} ({lines[end - 1].strip()!r}) is not a row of numbers "
            + f"separated by {name}.  The spectral data must be a table of "
            + "numbers at the end of the file; check the delimiter."
        )

    stray = next((i for i in range(first - 1, -1, -1) if _is_data_row(rows[i])), None)
    if stray is not None:
        breaking = next(i for i in range(stray + 1, first) if not _is_data_row(rows[i]))
        raise ValueError(
            f"Line {breaking + 1} ({lines[breaking].strip()!r}) is not a row of "
            + f"numbers separated by {name}, but it lies between data rows "
            + f"(line {stray + 1} and line {first + 1}).  Every line of the "
            + "table must hold numbers."
        )

    if not has_header:
        return None, first, end

    if first == 0:
        # Column names that all parse as numbers (e.g. sample IDs) put the
        # header row inside the numeric run; with no preamble it is line 1.
        return 0, 1, end
    if lines[first - 1].strip() == "":
        raise ValueError(
            f"Expected the header row on line {first}, directly above the "
            + f"first data row (line {first + 1}), but line {first} is blank."
        )
    header_first = rows[first - 1][0]
    if header_first.strip() != "" and _is_number(header_first):
        raise ValueError(
            f"Line {first} ({lines[first - 1].strip()!r}) starts with a number "
            + f"but is not a row of numbers separated by {name}.  Expected "
            + "either a data row or the header row of column names."
        )
    return first - 1, first, end


def detect_text_delimiter(lines: List[str]) -> Optional[str]:
    """Detect the delimiter of a table of spectral data in text.

    Each of tab, comma and whitespace runs splits every line; the delimiter
    that makes the most lines data rows (see ``find_text_table``) wins, then
    the one that splits those rows into the most columns; remaining ties go to
    the earlier candidate in that order.  Data rows are counted over the whole
    input, so a table broken by one bad line still selects its delimiter and
    the import reports the bad line.

    Args:
        lines: The input text, one string per line.

    Returns:
        ``"\\t"``, ``","``, or ``None`` for runs of whitespace.

    Raises:
        ValueError: If no candidate delimiter makes any line a data row.
    """
    best = None
    best_score = (0, 0)
    for delim in TEXT_DELIMITER_CANDIDATES:
        rows = [split_text_row(line, delim) for line in lines]
        data_rows = [row for row in rows if _is_data_row(row)]
        if not data_rows:
            continue
        score = (len(data_rows), max(_real_width(row) for row in data_rows))
        if score > best_score:
            best, best_score = delim, score

    if best_score == (0, 0):
        raise ValueError("No delimiter (tab, comma or whitespace) splits the input into rows of numbers.")
    return best


def guess_text_header_row(lines: List[str], delim: Optional[str]) -> Optional[int]:
    """Guess which line, if any, holds the column names of a text table.

    The line directly above the first data row is taken as the header row when
    it is not blank and has at least as many columns as that data row.  A
    shorter line, such as a line of instrument metadata, is not a header row.

    Args:
        lines: The input text, one string per line.
        delim: The field delimiter, or ``None`` for runs of whitespace.

    Returns:
        The 0-based index of the header row, or ``None`` when there is none.

    Raises:
        ValueError: As ``find_text_table`` does with ``has_header`` false.
    """
    _, first, _ = find_text_table(lines, delim, has_header=False)
    if first == 0 or lines[first - 1].strip() == "":
        return None
    header_width = _real_width(split_text_row(lines[first - 1], delim))
    if header_width < _real_width(split_text_row(lines[first], delim)):
        return None
    return first - 1


def read_spectra_text_lines(filename: str) -> List[str]:
    """Read a text file of spectra as lines, with the same decoding on every
    platform.

    The bytes are decoded as UTF-8 (a leading byte-order mark is removed); if
    they are not valid UTF-8, they are decoded as Windows-1252 (cp1252), the
    usual code page of Windows programs such as ASD ViewSpecPro.  Line endings
    (``"\\r\\n"``, ``"\\r"`` or ``"\\n"``) are normalized to ``"\\n"``.

    Args:
        filename: Path of the text file.

    Returns:
        The file's lines, each ending in ``"\\n"`` except possibly the last.

    Raises:
        UnicodeDecodeError: If the bytes are neither valid UTF-8 nor valid
            cp1252 (cp1252 leaves bytes 0x81, 0x8D, 0x8F, 0x90 and 0x9D
            undefined).
        OSError: If the file cannot be read.
    """
    with open(filename, "rb") as f:
        data = f.read()
    try:
        text = data.decode("utf-8-sig")
    except UnicodeDecodeError:
        text = data.decode("cp1252")
    return io.StringIO(text, newline=None).readlines()


def import_spectra_textfile(
    filename: str,
    delim="\t",
    has_header=True,
    wavelength_cols=WavelengthCols.ODD_COLS,
    wavelength_unit=None,
    ignore_value=None,
) -> List[Spectrum]:
    """
    Read a text file with ``read_spectra_text_lines`` and import its spectra
    with ``import_spectra_text``.
    """
    lines = read_spectra_text_lines(filename)

    return import_spectra_text(
        lines,
        delim=delim,
        has_header=has_header,
        wavelength_cols=wavelength_cols,
        wavelength_unit=wavelength_unit,
        ignore_value=ignore_value,
        source_name=os.path.basename(filename),
    )


def import_spectra_text(
    lines: List[str],
    delim="\t",
    has_header=True,
    wavelength_cols=WavelengthCols.ODD_COLS,
    wavelength_unit=None,
    ignore_value=None,
    source_name=None,
) -> List[Spectrum]:
    """
    Import spectra from lines of delimited text.

    The table is located with ``find_text_table``:  lines above it (and above
    its header row) are skipped, and trailing blank lines are ignored.  The
    header row, when present, otherwise the first data row, defines the column
    count.

    ``delim`` is the field delimiter, or ``None`` to split on runs of
    whitespace.

    Raises ``ValueError`` when the table cannot be located (see
    ``find_text_table``), when it has too few columns for ``wavelength_cols``,
    or when a data row has a different number of columns; each message names
    the line.
    """

    def split_line(line: str) -> List[str]:
        return split_text_row(line, delim)

    real_width = _real_width

    def make_spectrum_names(n):
        return [f"Spectrum {i}" for i in range(1, n + 1)]

    if wavelength_cols not in WavelengthCols:
        raise ValueError("wavelength_cols must be a value from WavelengthCols")

    header_index, first_data, end = find_text_table(lines, delim, has_header)

    # The header row when present, otherwise the first data row, defines the
    # real column count.  Trailing blank fields are padding artifacts and are
    # ignored; blank fields *within* this width are kept because they mark
    # where a shorter spectrum has ended.
    ref_index = header_index if has_header else first_data
    ref_desc = f"line {ref_index + 1} (the {'header row' if has_header else 'first data row'})"
    ref_desc_cap = ref_desc[0].upper() + ref_desc[1:]
    num_cols = real_width(split_line(lines[ref_index]))

    def strip_padding(parts: List[str]) -> List[str]:
        """Remove trailing blank padding fields that lie beyond ``num_cols``.

        Only blank (whitespace-only) fields *past* the real column count are
        dropped.  Blank fields that fall within the first ``num_cols`` columns
        are preserved, because inside the real data region an empty value is
        meaningful -- it marks where a shorter spectrum has ended.

        This does not pad rows that are shorter than ``num_cols``; such rows are
        left as-is so the caller's column-count check can reject them.

        Args:
            parts: The fields of a single row, as returned by ``split_line``.
                Not modified in place.

        Returns:
            A new list containing ``parts`` with any trailing blank fields
            beyond ``num_cols`` removed.
        """
        parts = list(parts)
        while len(parts) > num_cols and parts[-1].strip() == "":
            parts.pop()
        return parts

    if wavelength_cols == WavelengthCols.ODD_COLS:
        if num_cols < 2:
            raise ValueError(
                f"{ref_desc_cap} has fewer than two columns when split "
                + f"on {_delimiter_name(delim)}, so wavelengths cannot be in the odd columns."
            )

        if num_cols % 2 != 0:
            raise ValueError(
                f"{ref_desc_cap} has an odd number of columns ({num_cols}), "
                + "so wavelengths cannot be in the odd columns."
            )

    if wavelength_cols == WavelengthCols.FIRST_COL and num_cols <= 1:
        raise ValueError(
            f"{ref_desc_cap} has only one column when split on "
            + f"{_delimiter_name(delim)}, so wavelengths cannot be in the first column.  "
            + "Check the delimiter."
        )

    header_parts = None
    if has_header:
        header_parts = strip_padding(split_line(lines[header_index]))
    line_no = first_data + 1

    spectrum_names = []
    wavelength_names = []

    if wavelength_cols == WavelengthCols.ODD_COLS:
        num_spectra = num_cols // 2
        if has_header:
            spectrum_names = [header_parts[i] for i in range(1, num_cols, 2)]
            wavelength_names = [header_parts[i] for i in range(0, num_cols, 2)]
        else:
            spectrum_names = make_spectrum_names(num_spectra)
            wavelength_names = [None] * num_spectra

    elif wavelength_cols == WavelengthCols.FIRST_COL:
        num_spectra = num_cols - 1
        if has_header:
            spectrum_names = header_parts[1:]
            wavelength_names = [header_parts[0]] * num_spectra
        else:
            spectrum_names = make_spectrum_names(num_spectra)
            wavelength_names = [None] * num_spectra
    else:
        assert wavelength_cols == WavelengthCols.NO_WAVELENGTHS
        num_spectra = num_cols
        if has_header:
            spectrum_names = header_parts
        else:
            spectrum_names = make_spectrum_names(num_spectra)
        wavelength_names = [None] * num_spectra

    imported_spectra = []
    for i in range(num_spectra):
        spectrum_data = ImportedSpectrumData(spectrum_names[i], wavelength_names[i])

        if ignore_value is not None:
            spectrum_data.set_ignore_value(ignore_value)

        if wavelength_unit is not None:
            spectrum_data.set_wavelength_unit(wavelength_unit)

        imported_spectra.append(spectrum_data)

        # print(f'Spectrum {i}:  name="{spectrum_data.spectrum_name}" ' +
        #       f'allbands_name="{spectrum_data.allbands_name}"')

    for line in lines[first_data:end]:
        # Split the line, dropping any trailing blank fields that are just
        # delimiter padding (e.g. from Excel's tab-delimited export).
        line_parts = strip_padding(split_line(line))
        # print(f'Line {line_no} parts:  {line_parts}')

        # Every row must match the real column count.  A row with fewer columns,
        # or with actual (non-blank) data beyond the expected columns, is a
        # genuine mismatch and is rejected.  For the too-many case, name the
        # stray value and its column:  the raw file may end every row in a run
        # of delimiters, so a post-stripping column count alone would not match
        # what the user sees in their file.
        if len(line_parts) > num_cols:
            stray = next(i for i in range(num_cols, len(line_parts)) if line_parts[i].strip() != "")
            raise ValueError(
                f"Line {line_no} has a value ({line_parts[stray].strip()!r}) in "
                + f"column {stray + 1}, but {ref_desc} establishes only "
                + f"{num_cols} real columns.  Empty trailing columns (extra "
                + "delimiters from a spreadsheet export) are ignored, but a "
                + "column holding a value is never discarded."
            )

        if len(line_parts) < num_cols:
            raise ValueError(
                f"Line {line_no} has only {len(line_parts)} columns, "
                + f"but {ref_desc} has {num_cols} columns."
            )

        # Update each spectrum we are importing.
        for i in range(num_spectra):
            if wavelength_cols == WavelengthCols.ODD_COLS:
                wavelength = line_parts[i * 2]
                value = line_parts[i * 2 + 1]

            elif wavelength_cols == WavelengthCols.FIRST_COL:
                wavelength = line_parts[0]
                value = line_parts[i + 1]

            else:
                assert wavelength_cols == WavelengthCols.NO_WAVELENGTHS
                wavelength = None
                value = line_parts[i]

            # print(f' * Wavelength:  {wavelength}\t\tValue:  {value}')
            imported_spectra[i].add_value(wavelength, value)

        line_no += 1

    spectra = []
    for spectrum_data in imported_spectra:
        values = spectrum_data.spectral_values_as_ndarray()
        wavelengths = None
        if spectrum_data.has_wavelengths():
            wavelengths = spectrum_data.wavelength_values
        spectrum = NumPyArraySpectrum(
            values,
            name=spectrum_data.spectrum_name,
            source_name=source_name,
            wavelengths=wavelengths,
        )

        spectra.append(spectrum)

    return spectra
