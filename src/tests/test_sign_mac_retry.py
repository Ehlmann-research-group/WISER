"""
Tests for the retries around Apple's network services in the macOS signing scripts:
``run_retrying`` in src/devtools/sign_mac.py and ``sign`` in install-mac/sign_wiser.sh.

Nothing here contacts Apple: subprocess.run is replaced for the Python tests, and the shell
tests put a fake ``codesign`` first on PATH. Skipped inside a frozen bundle because both
scripts are build-time tools that are not shipped inside the app.
"""

import importlib.util
import os
import shutil
import struct
import subprocess
import sys
from pathlib import Path
from unittest import mock

import pytest

if getattr(sys, "frozen", False):
    pytest.skip("the signing scripts are build-time tools; skipped in frozen bundle", allow_module_level=True)

pytestmark = [pytest.mark.unit]

REPO_ROOT = Path(__file__).resolve().parents[2]
SIGN_WISER = REPO_ROOT / "install-mac" / "sign_wiser.sh"


def _load_sign_mac():
    script = REPO_ROOT / "src" / "devtools" / "sign_mac.py"
    spec = importlib.util.spec_from_file_location("sign_mac", script)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


sign_mac = _load_sign_mac()


def _done(returncode, stdout="", stderr=""):
    return subprocess.CompletedProcess(args=[], returncode=returncode, stdout=stdout, stderr=stderr)


def _run_with(results):
    with (
        mock.patch.object(sign_mac.subprocess, "run", side_effect=results) as run,
        mock.patch.object(sign_mac.time, "sleep") as sleep,
    ):
        try:
            out = sign_mac.run_retrying(["codesign", "x"], sign_mac.TIMESTAMP_UNAVAILABLE, capture=True)
        except subprocess.CalledProcessError as e:
            out = e
    return out, run, sleep


def test_retries_a_transient_failure_then_returns_the_output():
    out, run, sleep = _run_with(
        [_done(1, stderr="x: The timestamp service is not available."), _done(0, "ok")]
    )
    assert out == "ok"
    assert run.call_count == 2
    sleep.assert_called_once_with(sign_mac.RETRY_DELAY_S)


def test_other_failures_raise_on_the_first_attempt():
    out, run, sleep = _run_with([_done(1, stderr="x: no identity found")])
    assert isinstance(out, subprocess.CalledProcessError)
    assert run.call_count == 1
    sleep.assert_not_called()


def test_gives_up_after_the_last_attempt():
    transient = _done(1, stderr="The timestamp service is not available.")
    out, run, sleep = _run_with([transient] * sign_mac.RETRY_ATTEMPTS)
    assert isinstance(out, subprocess.CalledProcessError)
    assert run.call_count == sign_mac.RETRY_ATTEMPTS
    assert sleep.call_count == sign_mac.RETRY_ATTEMPTS - 1


def test_secrets_are_redacted_from_echoed_output(capsys):
    with mock.patch.object(sign_mac.subprocess, "run", return_value=_done(0, "pw=hunter2", "pw=hunter2")):
        sign_mac.run_retrying(["xcrun", "--password", "hunter2"], (), redact=["hunter2"])
    captured = capsys.readouterr()
    assert "hunter2" not in captured.out + captured.err


# --- install-mac/sign_wiser.sh ----------------------------------------------------------

FAKE_CODESIGN = """#!/usr/bin/env bash
# Records each call; fails the first $FAIL_TIMES signing calls with $FAIL_MESSAGE.
case " $* " in *" --verify "*) exit 0 ;; esac
n=$(( $(cat "$COUNTER" 2>/dev/null || echo 0) + 1 ))
echo "$n" > "$COUNTER"
if [ "$n" -le "$FAIL_TIMES" ]; then echo "$FAIL_MESSAGE" >&2; exit 1; fi
"""


def _macho_header() -> bytes:
    # A 64-bit x86_64 Mach-O executable header with no load commands; enough for `file`.
    return struct.pack("<IiiIIII", 0xFEEDFACF, 0x01000007, 3, 2, 0, 0, 0) + b"\0" * 4


@pytest.fixture
def fake_app(tmp_path):
    if shutil.which("bash") is None or shutil.which("file") is None:
        pytest.skip("needs bash and file")
    app = tmp_path / "WISER.app"
    (app / "Contents" / "MacOS").mkdir(parents=True)
    (app / "Contents" / "MacOS" / "WISER").write_bytes(_macho_header())
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    codesign = bin_dir / "codesign"
    codesign.write_text(FAKE_CODESIGN)
    codesign.chmod(0o755)
    probe = subprocess.run(
        ["file", str(app / "Contents" / "MacOS" / "WISER")], capture_output=True, text=True
    )
    if "Mach-O" not in probe.stdout:
        pytest.skip("this `file` does not recognise the Mach-O test header")
    return app, bin_dir, tmp_path / "count"


def _sign(fake_app, fail_times, message):
    app, bin_dir, counter = fake_app
    env = {
        **os.environ,
        "PATH": f"{bin_dir}{os.pathsep}{os.environ['PATH']}",
        "AD_CODESIGN_KEY_NAME": "Developer ID Application: Test",
        "SIGN_RETRY_DELAY": "0",
        "COUNTER": str(counter),
        "FAIL_TIMES": str(fail_times),
        "FAIL_MESSAGE": message,
    }
    proc = subprocess.run(["bash", str(SIGN_WISER), str(app)], env=env, capture_output=True, text=True)
    return proc, int(counter.read_text())


def test_shell_retries_an_unavailable_timestamp_service(fake_app):
    proc, calls = _sign(fake_app, 2, "WISER: The timestamp service is not available.")
    assert proc.returncode == 0, proc.stderr
    # Three tries for the executable, then one for the top-level app.
    assert calls == 4


def test_shell_stops_on_other_codesign_errors(fake_app):
    proc, calls = _sign(fake_app, 1, "WISER: errSecInternalComponent")
    assert proc.returncode != 0
    assert calls == 1


def test_shell_gives_up_after_the_last_attempt(fake_app):
    proc, calls = _sign(fake_app, 100, "WISER: The timestamp service is not available.")
    assert proc.returncode != 0
    assert calls == 6
    assert "did not answer after 6 attempts" in proc.stderr


def test_dmg_holds_the_app_beside_an_applications_link(tmp_path):
    app = tmp_path / "WISER.app"
    (app / "Contents").mkdir(parents=True)
    (app / "Contents" / "Info.plist").write_text("plist")
    dmg = tmp_path / "WISER-3.1.1-macos-arm64.dmg"
    seen = {}

    def fake_run(cmd, **kwargs):
        if cmd[1] == "create":
            src = Path(cmd[cmd.index("-srcfolder") + 1])
            seen["entries"] = sorted(p.name for p in src.iterdir())
            seen["link"] = os.readlink(src / "Applications")
            seen["plist"] = (src / "WISER.app" / "Contents" / "Info.plist").read_text()

    with mock.patch.object(sign_mac, "run", side_effect=fake_run):
        sign_mac.build_dmg(app, dmg, "WISER")

    assert seen == {"entries": ["Applications", "WISER.app"], "link": "/Applications", "plist": "plist"}
    # The app is back where it was and the staging folder is gone.
    assert (app / "Contents" / "Info.plist").read_text() == "plist"
    assert sorted(p.name for p in tmp_path.iterdir()) == ["WISER.app"]


def test_dmg_build_restores_the_app_when_hdiutil_fails(tmp_path):
    app = tmp_path / "WISER.app"
    app.mkdir()
    dmg = tmp_path / "WISER-3.1.1-macos-x64.dmg"

    with mock.patch.object(sign_mac, "run", side_effect=subprocess.CalledProcessError(1, ["hdiutil"])):
        with pytest.raises(subprocess.CalledProcessError):
            sign_mac.build_dmg(app, dmg, "WISER")

    assert sorted(p.name for p in tmp_path.iterdir()) == ["WISER.app"]
