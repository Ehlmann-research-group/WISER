"""
On the first run of a new version, WISER starts from the settings the newest earlier
version saved: find_previous_config picks that version's wiser-conf.json, and
ApplicationConfig.carry_forward keeps only the options this version still defines.
"""

import json
from unittest import mock

import tests.context  # noqa: F401

import pytest

from wiser.gui import app_config
from wiser.gui.app_config import ApplicationConfig, find_previous_config

pytestmark = [pytest.mark.unit]


def _version_dirs(tmp_path, *versions, prefix="WISER-"):
    for v in versions:
        d = tmp_path / f"{prefix}{v}"
        d.mkdir()
        (d / "wiser-conf.json").write_text(json.dumps({"general.version": v}))


@pytest.fixture
def current_311():
    with mock.patch.object(app_config.version, "VERSION", "3.1.1"):
        yield


def test_picks_the_newest_earlier_version(tmp_path, current_311):
    _version_dirs(tmp_path, "2.2b1", "3.0b0", "3.1.0", "3.1.0b2")
    found = find_previous_config(str(tmp_path / "WISER-3.1.1"))
    assert found == str(tmp_path / "WISER-3.1.0" / "wiser-conf.json")


def test_ignores_newer_versions_other_folders_and_folders_without_a_config(tmp_path, current_311):
    _version_dirs(tmp_path, "3.0b0", "3.2.0", "3.1.1")
    (tmp_path / "WISER-3.1.0").mkdir()  # no wiser-conf.json
    (tmp_path / "WISER-notes").mkdir()
    _version_dirs(tmp_path, "3.1.0", prefix="OTHER-")
    found = find_previous_config(str(tmp_path / "WISER-3.1.1"))
    assert found == str(tmp_path / "WISER-3.0b0" / "wiser-conf.json")


def test_works_with_the_linux_hidden_folder_prefix(tmp_path, current_311):
    _version_dirs(tmp_path, "3.1.0", prefix=".wiser-")
    found = find_previous_config(str(tmp_path / ".wiser-3.1.1"))
    assert found == str(tmp_path / ".wiser-3.1.0" / "wiser-conf.json")


def test_none_when_there_is_no_earlier_version(tmp_path, current_311):
    assert find_previous_config(str(tmp_path / "WISER-3.1.1")) is None


def test_carry_forward_keeps_known_options_and_drops_the_rest(tmp_path):
    previous = tmp_path / "wiser-conf.json"
    previous.write_text(
        json.dumps(
            {
                "general.version": "3.0b0",
                "general.online_bug_reporting": True,
                "raster.pixel_cursor_color": "cyan",
                "spectra.default_area_avg_x": "not a number",
                "plugin_paths": ["/plugins"],
                "removed.option": 5,
                "feature_flags.experimental": True,
            }
        )
    )

    config = ApplicationConfig()
    config.carry_forward(str(previous))

    assert config.get("general.online_bug_reporting") is True
    assert config.get("raster.pixel_cursor_color") == "cyan"
    assert config.get("plugin_paths") == ["/plugins"]
    # This version's own version, a default for a value that no longer converts,
    # and a default for an option the earlier version did not set.
    assert config.get("general.version") == app_config.version.VERSION
    assert config.get("spectra.default_area_avg_x") == 1
    assert config.get("spectra.default_area_avg_y") == 1
    assert config.get("removed.option") is None
    assert config.get("feature_flags.experimental") is None
