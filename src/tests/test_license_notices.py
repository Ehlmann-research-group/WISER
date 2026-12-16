"""
The About dialog and the Windows installer's license page restate the header of LICENSE
(copyright holders, no-endorsement clause, disclaimer). These tests fail when either one
drifts from LICENSE.
"""

import sys
from pathlib import Path

import pytest

from wiser.gui.generated.about_dialog_ui import Ui_AboutDialog

pytestmark = [pytest.mark.unit]

if getattr(sys, "frozen", False):
    pytest.skip("LICENSE and the installer sources are not in the frozen bundle", allow_module_level=True)

REPO_ROOT = Path(__file__).resolve().parents[2]


def _license_header_paragraphs():
    lines = (REPO_ROOT / "LICENSE").read_text(encoding="utf-8").splitlines()
    return [" ".join(lines[0:3]), lines[4], lines[6]]


def test_about_dialog_states_the_license_header():
    from PySide6.QtWidgets import QApplication, QDialog, QTextEdit

    app = QApplication.instance() or QApplication([])
    assert app is not None
    dialog = QDialog()
    Ui_AboutDialog().setupUi(dialog)
    shown = " ".join(w.toPlainText() for w in dialog.findChildren(QTextEdit))
    for paragraph in _license_header_paragraphs():
        assert paragraph in shown


def test_installer_license_page_states_the_license_header():
    rtf = (REPO_ROOT / "install-win" / "license.rtf").read_bytes().decode("cp1252")
    for paragraph in _license_header_paragraphs():
        assert paragraph.replace("©", "\\'a9") in rtf
