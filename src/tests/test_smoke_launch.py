"""``python -m wiser --smoke``: the launch check CI runs against every frozen build.

Each test runs WISER's entry point in a fresh interpreter, the way the frozen builds
are run, with an isolated home directory so the user's WISER config is not touched.
The failure-path tests replace ``wiser.gui.app`` with a stand-in module before the
entry point runs, so the import thread picks up the stand-in.
"""

import os
import subprocess
import sys
import textwrap

import tests.context  # noqa: F401 -- adds src/ to sys.path

import matplotlib
import pytest

pytestmark = [
    pytest.mark.smoke,
    pytest.mark.skipif(
        getattr(sys, "frozen", False),
        reason="needs a Python interpreter; the frozen builds run --smoke directly in CI",
    ),
]

SRC_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PASS_MARKER = "Smoke check passed: main window constructed, shown and closed."


def _run_smoke(home, inject: str = "") -> subprocess.CompletedProcess:
    script = textwrap.dedent(
        """
        import runpy
        import sys

        sys.argv = ["wiser", "--smoke"]
        {inject}
        runpy.run_module("wiser", run_name="__main__", alter_sys=True)
        """
    ).format(inject=inject)
    env = dict(os.environ)
    env.update(
        HOME=str(home),
        USERPROFILE=str(home),
        LOCALAPPDATA=str(home),
        MPLCONFIGDIR=matplotlib.get_configdir(),
        QT_QPA_PLATFORM="offscreen",
    )
    return subprocess.run(
        [sys.executable, "-c", script],
        cwd=SRC_DIR,
        env=env,
        capture_output=True,
        text=True,
        timeout=200,
    )


def test_smoke_constructs_and_closes_main_window(tmp_path):
    result = _run_smoke(tmp_path)
    assert result.returncode == 0, result.stderr
    assert PASS_MARKER in result.stdout


def _stand_in_app_module(class_body: str) -> str:
    return (
        "import types\n"
        "from PySide6.QtWidgets import QMainWindow\n"
        "class DataVisualizerApp(QMainWindow):\n"
        + textwrap.indent(textwrap.dedent(class_body), "    ")
        + "\n"
        "stand_in = types.ModuleType('wiser.gui.app')\n"
        "stand_in.DataVisualizerApp = DataVisualizerApp\n"
        "sys.modules['wiser.gui.app'] = stand_in\n"
    )


def test_smoke_exits_1_when_gui_import_fails(tmp_path):
    result = _run_smoke(tmp_path, "sys.modules['wiser.gui.app'] = None")
    assert result.returncode == 1
    assert "Smoke check failed: WISER could not start." in result.stderr
    assert "ModuleNotFoundError: import of wiser.gui.app halted" in result.stderr
    assert PASS_MARKER not in result.stdout


def test_smoke_exits_1_when_main_window_constructor_raises(tmp_path):
    inject = _stand_in_app_module(
        """
        def __init__(self, **kwargs):
            raise RuntimeError("main window constructor failed")
        """
    )
    result = _run_smoke(tmp_path, inject)
    assert result.returncode == 1
    assert "Smoke check failed: WISER could not start." in result.stderr
    assert "main window constructor failed" in result.stderr
    assert PASS_MARKER not in result.stdout


def test_smoke_exits_1_on_exception_in_qt_event_handler(tmp_path):
    inject = _stand_in_app_module(
        """
        def __init__(self, **kwargs):
            super().__init__()

        def closeEvent(self, event):
            raise RuntimeError("close handler failed")
        """
    )
    result = _run_smoke(tmp_path, inject)
    assert result.returncode == 1
    assert "Smoke check failed: unhandled exception" in result.stderr
    assert "close handler failed" in result.stderr
    assert PASS_MARKER not in result.stdout


def test_smoke_exits_1_when_event_loop_ends_before_main_window_closes(tmp_path):
    inject = _stand_in_app_module(
        """
        def __init__(self, **kwargs):
            super().__init__()
            QApplication.instance().quit()
        """
    )
    inject = "from PySide6.QtWidgets import QApplication\n" + inject
    result = _run_smoke(tmp_path, inject)
    assert result.returncode == 1
    assert "Smoke check failed: the event loop ended before the main window closed." in result.stderr
    assert PASS_MARKER not in result.stdout


def test_smoke_exits_1_when_main_window_refuses_to_close(tmp_path):
    inject = _stand_in_app_module(
        """
        def __init__(self, **kwargs):
            super().__init__()

        def closeEvent(self, event):
            event.ignore()
        """
    )
    result = _run_smoke(tmp_path, inject)
    assert result.returncode == 1
    assert "Smoke check failed: the main window refused to close." in result.stderr
    assert PASS_MARKER not in result.stdout
