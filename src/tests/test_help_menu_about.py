"""Help > About WISER and File > Settings... on platforms without a macOS application menu."""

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


@pytest.mark.parametrize("system_name", ["Linux", "Windows"])
def test_file_menu_has_settings(system_name):
    with mock.patch.object(app_module.platform, "system", return_value=system_name):
        model = WiserTestModel()
    try:
        actions = {a.text(): a for a in model.main_window._file_menu.actions()}
        assert "Settings..." in actions

        with mock.patch.object(app_module, "AppConfigDialog") as config_dialog:
            actions["Settings..."].trigger()
        config_dialog.assert_called_once_with(model.app_state, parent=model.main_window)
        config_dialog.return_value.exec.assert_called_once_with()
    finally:
        model.close_app()


def test_macos_settings_stay_in_app_menu():
    with mock.patch.object(app_module.platform, "system", return_value="Darwin"):
        model = WiserTestModel()
    try:
        file_actions = [a.text() for a in model.main_window._file_menu.actions()]
        app_actions = [a.text() for a in model.main_window._app_menu.actions()]
        assert "Settings..." not in file_actions
        assert "Preferences..." in app_actions
    finally:
        model.close_app()
