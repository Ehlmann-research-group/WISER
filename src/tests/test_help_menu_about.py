"""Help > About WISER on platforms without a macOS application menu."""

from unittest import mock

import tests.context  # noqa: F401 -- adds src/ to sys.path

import pytest

from test_utils.test_model import WiserTestModel
from wiser.gui import app as app_module

pytestmark = [
    pytest.mark.smoke,
]


@pytest.mark.parametrize("system_name", ["Linux", "Windows"])
def test_help_menu_has_about_wiser(system_name):
    with mock.patch.object(app_module.platform, "system", return_value=system_name):
        model = WiserTestModel()
    try:
        actions = {a.text(): a for a in model.main_window._help_menu.actions()}
        assert "About WISER" in actions

        with mock.patch.object(app_module, "AboutDialog") as about_dialog:
            actions["About WISER"].trigger()
        about_dialog.assert_called_once_with(model.main_window)
        about_dialog.return_value.exec.assert_called_once_with()
    finally:
        model.close_app()
