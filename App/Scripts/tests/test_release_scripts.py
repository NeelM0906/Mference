"""Argument and prerequisite checks of App/Scripts/release.sh and bundle.sh's
--developer-id mode. Every case stops before anything is built, signed,
notarized or uploaded, and none touches the network. Stdlib only:

    python3 App/Scripts/tests/test_release_scripts.py
"""

import os
import plistlib
import subprocess
import unittest
from pathlib import Path

APP_DIR = Path(__file__).resolve().parents[2]
RELEASE = APP_DIR / "Scripts" / "release.sh"
BUNDLE = APP_DIR / "Scripts" / "bundle.sh"


def run(script, *args, env=None):
    return subprocess.run(
        [str(script), *args],
        capture_output=True,
        text=True,
        env={**os.environ, **(env or {})},
        timeout=60,
    )


def plist_version():
    with open(APP_DIR / "Resources" / "Info.plist", "rb") as handle:
        return plistlib.load(handle)["CFBundleShortVersionString"]


class ReleaseScriptTests(unittest.TestCase):
    def test_help_names_the_stable_download(self):
        result = run(RELEASE, "--help")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("releases/latest/download/Mference.dmg", result.stdout)

    def test_needs_a_version(self):
        self.assertEqual(run(RELEASE).returncode, 64)

    def test_refuses_a_malformed_version(self):
        result = run(RELEASE, "three", "--check")
        self.assertEqual(result.returncode, 64)
        self.assertIn("version must look like", result.stderr)

    def test_refuses_an_unknown_flag(self):
        self.assertEqual(run(RELEASE, "0.3.0", "--sign-anything").returncode, 64)

    def test_refuses_two_versions(self):
        self.assertEqual(run(RELEASE, "0.3.0", "0.3.1").returncode, 64)

    def test_version_must_match_info_plist_before_any_keychain_check(self):
        current = plist_version()
        other = "999.0.0" if current != "999.0.0" else "998.0.0"
        result = run(RELEASE, other, "--check")
        self.assertEqual(result.returncode, 65)
        self.assertIn(f"Info.plist says {current}, not {other}", result.stderr)
        # Stopped before the signing identity and notary checks.
        self.assertNotIn("signing identity", result.stdout + result.stderr)
        self.assertNotIn("notarytool", result.stdout + result.stderr)

    def test_leading_v_is_accepted(self):
        result = run(RELEASE, "v999.0.0", "--check")
        self.assertEqual(result.returncode, 65)
        self.assertIn("not 999.0.0", result.stderr)


class BundleDeveloperIDTests(unittest.TestCase):
    def test_developer_id_refuses_ad_hoc_before_building(self):
        result = run(BUNDLE, "--developer-id", env={"MFERENCE_SIGN_IDENTITY": "-"})
        self.assertEqual(result.returncode, 78)
        self.assertIn("Developer ID Application", result.stderr)
        self.assertNotIn("Compiling", result.stdout + result.stderr)

    def test_unknown_flag(self):
        self.assertEqual(run(BUNDLE, "--notarize").returncode, 64)


if __name__ == "__main__":
    unittest.main()
