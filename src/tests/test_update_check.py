"""
The update check asks GitHub at most once a day for the latest release, remembers it,
and announces only a version newer than this WISER. Nothing here touches the network:
the fetch is replaced, or urlopen is mocked.
"""

import io
import json
from datetime import datetime, timedelta, timezone
from unittest import mock

import tests.context  # noqa: F401

import pytest
from PySide6.QtCore import QCoreApplication

from wiser.gui import update_check
from wiser.gui.app_config import ApplicationConfig
from wiser.gui.update_check import UpdateChecker, check_due, fetch_latest_version, is_newer

pytestmark = [pytest.mark.unit]

NOW = datetime(2026, 12, 23, 12, 0, tzinfo=timezone.utc)


@pytest.fixture(autouse=True)
def current_311():
    with mock.patch.object(update_check.version, "VERSION", "3.1.1"):
        yield


@pytest.fixture
def qapp():
    return QCoreApplication.instance() or QCoreApplication([])


@pytest.mark.parametrize(
    "candidate, newer",
    [("3.1.2", True), ("3.2.0", True), ("4.0b0", True), ("3.1.1", False), ("3.1.0", False), ("3.1.2b1", True)],
)
def test_is_newer(candidate, newer):
    assert is_newer(candidate) is newer


@pytest.mark.parametrize("candidate", ["", "latest", "v3.1.2", None])
def test_is_newer_is_false_for_anything_but_a_version(candidate):
    assert is_newer(candidate) is False


@pytest.mark.parametrize(
    "last, due",
    [
        ("", True),
        ("garbage", True),
        ((NOW - timedelta(hours=25)).isoformat(), True),
        ((NOW - timedelta(hours=2)).isoformat(), False),
        ("2026-12-23T10:00:00", False),  # no time zone: read as UTC
    ],
)
def test_check_due(last, due):
    assert check_due(last, NOW) is due


def _response(payload):
    return mock.MagicMock(
        __enter__=lambda self: io.BytesIO(json.dumps(payload).encode()), __exit__=lambda *a: False
    )


@pytest.mark.parametrize("tag, found", [("v3.1.2", "3.1.2"), ("3.2.0", "3.2.0"), ("nightly", None)])
def test_fetch_latest_version_reads_the_tag(tag, found):
    with mock.patch.object(update_check.urllib.request, "urlopen", return_value=_response({"tag_name": tag})):
        assert fetch_latest_version() == found


def _checker(qapp, fetch, **settings):
    config = ApplicationConfig()
    for key, value in settings.items():
        config.set(f"general.{key}", value)
    saved = mock.MagicMock()
    checker = UpdateChecker(config, saved, fetch=fetch)
    announced = []
    checker.update_available.connect(announced.append)
    return checker, config, saved, announced


def _wait_for(qapp, condition, timeout_s=5.0):
    deadline = datetime.now() + timedelta(seconds=timeout_s)
    while not condition() and datetime.now() < deadline:
        qapp.processEvents()
    return condition()


def test_a_due_check_records_and_announces_a_newer_release(qapp):
    checker, config, saved, announced = _checker(qapp, lambda: "3.1.2")
    checker.start(now=NOW)
    assert _wait_for(qapp, lambda: announced)
    assert announced == ["3.1.2"]
    assert config.get("general.latest_known_version") == "3.1.2"
    assert config.get("general.last_update_check")
    saved.assert_called_once()


def test_a_known_newer_release_is_announced_without_asking_again(qapp):
    fetch = mock.MagicMock()
    checker, _, _, announced = _checker(
        qapp, fetch, latest_known_version="3.2.0", last_update_check=(NOW - timedelta(hours=1)).isoformat()
    )
    checker.start(now=NOW)
    assert announced == ["3.2.0"]
    fetch.assert_not_called()


def test_nothing_is_announced_for_this_or_an_older_release(qapp):
    checker, _, saved, announced = _checker(qapp, lambda: "3.1.1")
    checker.start(now=NOW)
    assert _wait_for(qapp, lambda: saved.called)
    assert announced == []


def test_turned_off_means_no_request_and_no_notice(qapp):
    fetch = mock.MagicMock()
    checker, _, _, announced = _checker(qapp, fetch, check_for_updates=False, latest_known_version="3.2.0")
    checker.start(now=NOW)
    assert announced == []
    fetch.assert_not_called()


def test_a_failed_request_is_ignored(qapp):
    def offline():
        raise OSError("offline")

    checker, config, saved, announced = _checker(qapp, offline)
    checker.start(now=NOW)
    _wait_for(qapp, lambda: False, timeout_s=0.5)
    assert announced == []
    saved.assert_not_called()
    assert config.get("general.last_update_check") == ""
