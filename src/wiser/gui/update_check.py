"""
Tells the user when a newer WISER release is out.

At most once a day, a background thread asks GitHub's API for the latest release
(pre-releases are never "latest") and records its version in the configuration. When
that version is newer than this one, the main window shows a link to the release page in
its status bar; it keeps showing it on later launches without asking GitHub again. The
request carries nothing but a User-Agent naming the WISER version, and any failure,
such as being offline, is logged and otherwise ignored. Turned off by the
general.check_for_updates preference.
"""

import json
import logging
import ssl
import threading
import urllib.request
from datetime import datetime, timedelta, timezone
from typing import Callable, Optional

from PySide6.QtCore import QObject, Signal

from wiser import version
from wiser.gui.app_config import ApplicationConfig, version_key

logger = logging.getLogger(__name__)

LATEST_RELEASE_API = "https://api.github.com/repos/Ehlmann-research-group/WISER/releases/latest"
RELEASES_PAGE = "https://github.com/Ehlmann-research-group/WISER/releases/latest"
CHECK_INTERVAL = timedelta(days=1)
REQUEST_TIMEOUT_S = 10


def is_newer(candidate: str, current: str = version.VERSION) -> bool:
    """True if candidate is a version later than current; False if either is not a version."""
    candidate_key, current_key = version_key(candidate or ""), version_key(current)
    return candidate_key is not None and current_key is not None and candidate_key > current_key


def check_due(last_check: str, now: datetime) -> bool:
    """True if the last check, an ISO-8601 time, was a day or more ago, or never happened."""
    try:
        last = datetime.fromisoformat(last_check)
    except (TypeError, ValueError):
        return True
    if last.tzinfo is None:
        last = last.replace(tzinfo=timezone.utc)
    return now - last >= CHECK_INTERVAL


def _ssl_context() -> ssl.SSLContext:
    # A frozen bundle may not find the system's certificates; certifi ships its own.
    try:
        import certifi

        return ssl.create_default_context(cafile=certifi.where())
    except ImportError:
        return ssl.create_default_context()


def fetch_latest_version(timeout: float = REQUEST_TIMEOUT_S) -> Optional[str]:
    """Returns the version of the latest WISER release, e.g. 3.1.1, or None if its tag is not one."""
    request = urllib.request.Request(
        LATEST_RELEASE_API,
        headers={"Accept": "application/vnd.github+json", "User-Agent": f"WISER/{version.VERSION}"},
    )
    with urllib.request.urlopen(request, timeout=timeout, context=_ssl_context()) as response:
        release = json.load(response)
    tag = str(release.get("tag_name", ""))
    found = tag[1:] if tag.startswith("v") else tag
    return found if version_key(found) is not None else None


class UpdateChecker(QObject):
    """
    Emits update_available(version) when a release newer than this WISER is known or
    found, and again only if a still newer one turns up. Create it in the GUI thread: the network request runs on a
    worker thread, and its result returns to this object's thread through a signal.
    """

    update_available = Signal(str)
    _fetched = Signal(str)

    def __init__(
        self,
        config: ApplicationConfig,
        save_config: Callable[[], None],
        fetch: Callable[[], Optional[str]] = fetch_latest_version,
        parent: Optional[QObject] = None,
    ):
        super().__init__(parent)
        self._config = config
        self._save_config = save_config
        self._fetch = fetch
        self._announced: Optional[str] = None
        self._fetched.connect(self._on_fetched)

    def start(self, now: Optional[datetime] = None) -> None:
        if not self._config.get("general.check_for_updates"):
            return
        self._announce(self._config.get("general.latest_known_version"))

        now = now or datetime.now(timezone.utc)
        if check_due(self._config.get("general.last_update_check"), now):
            threading.Thread(target=self._run, name="wiser-update-check", daemon=True).start()

    def _run(self) -> None:
        try:
            latest = self._fetch() or ""
        except Exception as e:
            logger.info(f"Could not check for a newer WISER release: {e}")
            return
        self._fetched.emit(latest)

    def _on_fetched(self, latest: str) -> None:
        self._config.set("general.last_update_check", datetime.now(timezone.utc).isoformat())
        if latest:
            self._config.set("general.latest_known_version", latest)
        try:
            self._save_config()
        except OSError:
            logger.exception("Could not save the update-check time")
        self._announce(latest)

    def _announce(self, candidate: str) -> None:
        if is_newer(candidate) and (self._announced is None or is_newer(candidate, self._announced)):
            self._announced = candidate
            self.update_available.emit(candidate)
