"""Tests for the hint a PDS4 open gives when an ENVI header beside the data has wavelengths.

CRISM ATO PDS4 products (``urn:nasa:pds:crism_ato_s_iof_lml``) carry no band
wavelengths in the label; it only references a separate wavelength-table
product.  The ENVI header beside each ``.img`` lists them, so opening the
``.img`` (ENVI) gives wavelengths.  Opening the ``.xml`` keeps the PDS4 driver
and band numbers, and tells the user where the wavelengths are.

The fixture is the real ATO label trimmed to 3 bands x 2 lines x 4 samples.
"""

import logging
import os
import shutil

import pytest

import tests.context  # noqa: F401 -- adds src/ to sys.path

from wiser.raster.dataset_impl import PDS4_GDALRasterDataImpl, QMessageBox
from wiser.raster.loader import RasterDataLoader

pytestmark = [pytest.mark.functional]

FIXTURE_DIR = os.path.join(os.path.dirname(__file__), "..", "test_utils", "test_datasets", "pds4_crism_ato")
STEM = "ato00027155_01_if126s_lmlp"


@pytest.fixture
def ato_product(tmp_path):
    """A copy of the trimmed ATO product: label, data file and ENVI header."""
    for ext in (".xml", ".img", ".hdr"):
        shutil.copy(os.path.join(FIXTURE_DIR, STEM + ext), tmp_path)
    return tmp_path


def _hint_records(caplog):
    return [r for r in caplog.records if r.levelno == logging.WARNING and "ENVI header" in r.getMessage()]


def test_non_interactive_open_logs_where_the_wavelengths_are(ato_product, caplog):
    label = str(ato_product / f"{STEM}.xml")

    with caplog.at_level(logging.WARNING, logger="wiser.raster.dataset_impl"):
        [impl] = PDS4_GDALRasterDataImpl.try_load_file(label, interactive=False)

    [record] = _hint_records(caplog)
    assert str(ato_product / f"{STEM}.img") in record.getMessage()
    assert str(ato_product / f"{STEM}.hdr") in record.getMessage()
    # The PDS4 driver stays in charge; the hint does not switch formats.
    assert type(impl) is PDS4_GDALRasterDataImpl
    assert not any("wavelength" in b for b in impl.read_band_info())


def test_interactive_open_tells_the_user(ato_product, monkeypatch):
    shown = []
    monkeypatch.setattr(QMessageBox, "information", lambda *args: shown.append(args))

    datasets = RasterDataLoader().load_from_file(str(ato_product / f"{STEM}.xml"))

    assert len(datasets) == 1
    [args] = shown
    assert str(ato_product / f"{STEM}.img") in args[2]


@pytest.mark.parametrize("header", [None, "ENVI\nsamples = 4\nlines = 2\nbands = 3\n"])
def test_no_hint_without_a_header_that_lists_wavelengths(ato_product, caplog, header):
    hdr = ato_product / f"{STEM}.hdr"
    if header is None:
        hdr.unlink()
    else:
        hdr.write_text(header)

    with caplog.at_level(logging.WARNING, logger="wiser.raster.dataset_impl"):
        PDS4_GDALRasterDataImpl.try_load_file(str(ato_product / f"{STEM}.xml"), interactive=False)

    assert _hint_records(caplog) == []


def test_no_hint_when_the_label_has_wavelengths(ato_product, caplog, monkeypatch):
    monkeypatch.setattr(
        PDS4_GDALRasterDataImpl, "read_band_info", lambda self: [{"index": 0, "wavelength": 1.0}]
    )

    with caplog.at_level(logging.WARNING, logger="wiser.raster.dataset_impl"):
        PDS4_GDALRasterDataImpl.try_load_file(str(ato_product / f"{STEM}.xml"), interactive=False)

    assert _hint_records(caplog) == []
