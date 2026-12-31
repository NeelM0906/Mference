"""Tests for the UI harness scripts: App/Scripts/check-no-ui-harness.sh (the
release guard bundle.sh runs) and the argument checks of
App/Scripts/ui-harness.sh. Model-free, offline, and they build nothing. Run
with:

    python3 App/Scripts/tests/test_ui_harness_scripts.py
"""

from __future__ import annotations

import os
import pathlib
import subprocess
import tempfile
import time
import unittest

SCRIPTS = pathlib.Path(__file__).resolve().parents[1]
CHECK = SCRIPTS / "check-no-ui-harness.sh"
HARNESS = SCRIPTS / "ui-harness.sh"


class CheckNoUIHarnessTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = pathlib.Path(self.tmp.name)

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def binary(self, name: str, marker: bytes | None, filler_lines: int = 0) -> pathlib.Path:
        path = self.dir / name
        with path.open("wb") as out:
            out.write(b"\x00\x01header-string-one\x00")
            if marker:
                out.write(b"\x00" + marker + b"\x00")
            # Plenty of strings after the marker: `grep -q` stops reading at
            # the first match, so `strings` gets SIGPIPE on what is left.
            for index in range(filler_lines):
                out.write(b"\x00filler string number %d of the binary\x00" % index)
        return path

    def run_check(self, path: pathlib.Path) -> subprocess.CompletedProcess[str]:
        return subprocess.run(["bash", str(CHECK), str(path)], capture_output=True, text=True, timeout=60)

    def test_clean_binary_passes(self) -> None:
        self.assertEqual(self.run_check(self.binary("clean", None, 2_000)).returncode, 0)

    def test_binary_naming_the_variable_fails(self) -> None:
        self.assertEqual(self.run_check(self.binary("small", b"MFERENCE_UI_HARNESS")).returncode, 1)

    def test_binary_with_harness_types_fails_even_when_grep_stops_early(self) -> None:
        result = self.run_check(self.binary("large", b"$s15MferenceAppCore9UIHarnessO", 200_000))
        self.assertEqual(result.returncode, 1, result.stderr)

    def test_unreadable_executable_is_an_error(self) -> None:
        result = self.run_check(self.dir / "missing")
        self.assertNotIn(result.returncode, (0, 1), "a missing executable must not pass or look like a find")


class UIHarnessScriptArgumentTests(unittest.TestCase):
    def run_harness(self, *args: str) -> subprocess.CompletedProcess[str]:
        env = dict(os.environ, MFERENCE_LOCK="/nonexistent/lock.sh")
        return subprocess.run(["bash", str(HARNESS), *args], capture_output=True, text=True, timeout=60, env=env)

    def test_unknown_option_is_refused(self) -> None:
        self.assertEqual(self.run_harness("--bogus").returncode, 64)

    def test_build_only_still_requires_a_debug_harness(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            env = dict(os.environ, MFERENCE_UI_HARNESS_BIN_DIR=tmp)
            result = subprocess.run(["bash", str(HARNESS), "--no-build", "--build-only"],
                                    capture_output=True, text=True, timeout=60, env=env)
        self.assertEqual(result.returncode, 1, result.stderr)
        self.assertIn("MferenceMac not found", result.stderr)

    def test_missing_fixture_is_refused_before_building(self) -> None:
        result = self.run_harness("--no-build", "/nonexistent/ui-harness-fixture")
        self.assertEqual(result.returncode, 66, result.stderr)

    def test_a_debug_binary_without_the_harness_is_refused(self) -> None:
        # A stale build from before the harness would run the real services
        # under the harness bundle: refused before anything is assembled.
        with tempfile.TemporaryDirectory() as tmp:
            bin_dir = pathlib.Path(tmp) / "debug"
            bin_dir.mkdir()
            exe = bin_dir / "MferenceMac"
            exe.write_bytes(b"\x00a debug build from before the harness\x00")
            exe.chmod(0o755)
            env = dict(os.environ, MFERENCE_LOCK="/nonexistent/lock.sh", MFERENCE_UI_HARNESS_BIN_DIR=str(bin_dir))
            result = subprocess.run(["bash", str(HARNESS), "--no-build"], capture_output=True, text=True,
                                    timeout=60, env=env)
        self.assertEqual(result.returncode, 1, result.stderr)
        self.assertIn("does not contain the UI harness", result.stderr)

    def test_each_checkout_has_its_own_defaults_suite(self) -> None:
        # One bundle ID everywhere (one computer-use grant); the defaults
        # suite, wiped at launch, is the checkout's own.
        self.assertIn('BUNDLE_ID="ai.mference.app.uiharness"\n', HARNESS.read_text())
        suites = []
        with tempfile.TemporaryDirectory() as tmp:
            for name in ("one", "two"):
                scripts = pathlib.Path(tmp) / name / "App/Scripts"
                scripts.mkdir(parents=True)
                (scripts / "ui-harness.sh").write_bytes(HARNESS.read_bytes())
                result = subprocess.run(["bash", str(scripts / "ui-harness.sh"), "--defaults-suite"],
                                        capture_output=True, text=True, timeout=60)
                self.assertEqual(result.returncode, 0, result.stderr)
                suites.append(result.stdout.strip())
        self.assertTrue(all(i.startswith("ai.mference.app.uiharness.") and len(i) > 27 for i in suites), suites)
        self.assertNotEqual(suites[0], suites[1])
        self.assertEqual(self.run_harness("--defaults-suite").stdout.strip(),
                         self.run_harness("--defaults-suite").stdout.strip())
        text = HARNESS.read_text()
        self.assertIn('defaults delete "$DEFAULTS_SUITE"', text)
        self.assertNotIn('defaults delete "$BUNDLE_ID"', text)

class UIHarnessQuitScopeTests(unittest.TestCase):
    """`--quit` acts on this checkout's harness app only: another
    worktree's harness, a different bundle path, is left running."""

    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        root = pathlib.Path(self.tmp.name)
        # A stand-in for another worktree's harness: sleep, run with that
        # bundle's executable path as its argv[0], so pgrep sees the same.
        exe = root / "other worktree/App/build/ui-harness/Mference Harness.app/Contents/MacOS/Mference"
        self.other = subprocess.Popen([str(exe), "60"], executable="/bin/sleep")
        self.env = dict(os.environ, MFERENCE_LOCK="/nonexistent/lock.sh")
        time.sleep(0.2)

    def tearDown(self) -> None:
        self.other.kill()
        self.other.wait()
        self.tmp.cleanup()

    def test_quit_leaves_another_worktrees_harness_running(self) -> None:
        seen = subprocess.run(["pgrep", "-f", "other worktree/App/build/ui-harness/Mference Harness"],
                              capture_output=True, text=True)
        self.assertEqual(seen.stdout.split(), [str(self.other.pid)], "the stand-in is not visible to pgrep")
        own = subprocess.run(["pgrep", "-f", f"^{HARNESS.parents[1]}/build/ui-harness/"], capture_output=True)
        if own.returncode == 0:
            self.skipTest("this checkout's own harness app is running")
        result = subprocess.run(["bash", str(HARNESS), "--quit"], capture_output=True, text=True,
                                timeout=60, env=self.env)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("not running", result.stdout)
        self.assertIsNone(self.other.poll(), "another worktree's harness was stopped")
        self.assertNotIn("tell application id", HARNESS.read_text(), "a quit by bundle ID reaches every checkout's harness")

    def test_launch_warns_when_another_checkouts_harness_runs(self) -> None:
        # Every checkout's harness shares one bundle ID, so computer use
        # cannot tell them apart: a launch says which other one is running.
        with tempfile.TemporaryDirectory() as tmp:
            bin_dir = pathlib.Path(tmp) / "debug"
            bin_dir.mkdir()
            exe = bin_dir / "MferenceMac"
            exe.write_bytes(b"\x00no harness here\x00")
            exe.chmod(0o755)
            env = dict(self.env, MFERENCE_UI_HARNESS_BIN_DIR=str(bin_dir))
            result = subprocess.run(["bash", str(HARNESS), "--no-build"], capture_output=True, text=True,
                                    timeout=60, env=env)
        self.assertIn("another checkout's harness is running", result.stderr)
        self.assertIn("other worktree/App/build/ui-harness", result.stderr)
        self.assertIsNone(self.other.poll())

    def test_quit_stops_this_checkouts_harness(self) -> None:
        own_exe = HARNESS.parents[1] / "build/ui-harness/Mference Harness.app/Contents/MacOS/Mference"
        if subprocess.run(["pgrep", "-f", f"^{own_exe}"], capture_output=True).returncode == 0:
            self.skipTest("this checkout's own harness app is running")
        mine = subprocess.Popen([str(own_exe), "60"], executable="/bin/sleep")
        try:
            time.sleep(0.2)
            result = subprocess.run(["bash", str(HARNESS), "--quit"], capture_output=True, text=True,
                                    timeout=60, env=self.env)
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertIn("quit", result.stdout)
            self.assertIsNotNone(mine.wait(timeout=10))
            self.assertIsNone(self.other.poll(), "another worktree's harness was stopped")
        finally:
            mine.kill()
            mine.wait()


if __name__ == "__main__":
    unittest.main()
