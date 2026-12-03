"""Tests for install.sh, the one-line curl | bash installer, and for the
prerequisite checks of App/Scripts/release_unsigned.sh.

Model-free and offline: each test builds a fake Mference.app, puts it in a
disk image with hdiutil, serves it through a file:// base URL, and installs into a temporary
directory with a temporary HOME (for the Trash). Run with:

    python3 App/Scripts/tests/test_install_script.py
"""

import hashlib
import os
import pathlib
import shutil
import subprocess
import tempfile
import unittest

REPO = pathlib.Path(__file__).resolve().parents[3]
INSTALL = REPO / "install.sh"


def make_app(root: pathlib.Path, version: str) -> pathlib.Path:
    app = root / "Mference.app"
    macos = app / "Contents" / "MacOS"
    macos.mkdir(parents=True)
    exe = macos / "Mference"
    exe.write_text("#!/bin/sh\nexit 0\n")
    exe.chmod(0o755)
    (app / "Contents" / "Info.plist").write_text(
        '<?xml version="1.0" encoding="UTF-8"?>\n'
        '<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" '
        '"http://www.apple.com/DTDs/PropertyList-1.0.dtd">\n'
        '<plist version="1.0"><dict>'
        f"<key>CFBundleShortVersionString</key><string>{version}</string>"
        "</dict></plist>\n"
    )
    return app


class InstallScriptTests(unittest.TestCase):
    def setUp(self):
        self.tmp = pathlib.Path(tempfile.mkdtemp(prefix="mference-install-test."))
        self.addCleanup(shutil.rmtree, self.tmp, ignore_errors=True)
        self.release = self.tmp / "release"
        self.release.mkdir()
        self.apps = self.tmp / "Applications"
        self.home = self.tmp / "home"
        self.home.mkdir()

    def publish_folder(self, folder: pathlib.Path, checksum: str | None = None) -> None:
        dmg_path = self.release / "Mference.dmg"
        dmg_path.unlink(missing_ok=True)
        subprocess.run(["hdiutil", "create", "-quiet", "-volname", "Mference", "-srcfolder", str(folder),
                        "-fs", "APFS", "-format", "ULFO", "-ov", str(dmg_path)], check=True)
        digest = checksum or hashlib.sha256(dmg_path.read_bytes()).hexdigest()
        (self.release / "Mference.dmg.sha256").write_text(f"{digest}  Mference.dmg\n")

    def publish(self, version: str, checksum: str | None = None) -> None:
        src = self.tmp / f"src-{version}"
        src.mkdir()
        make_app(src, version)
        (src / "Applications").symlink_to("/Applications")
        self.publish_folder(src, checksum)

    def run_install(self, piped: bool = False) -> subprocess.CompletedProcess:
        env = dict(os.environ)
        env.update(
            HOME=str(self.home),
            MFERENCE_INSTALL_BASE_URL=self.release.as_uri(),
            MFERENCE_INSTALL_DIR=str(self.apps),
        )
        if piped:
            return subprocess.run(["bash"], input=INSTALL.read_text(), env=env,
                                  capture_output=True, text=True)
        return subprocess.run(["bash", str(INSTALL)], env=env, capture_output=True, text=True)

    def installed_version(self) -> str:
        plist = self.apps / "Mference.app" / "Contents" / "Info.plist"
        return subprocess.run(
            ["/usr/libexec/PlistBuddy", "-c", "Print CFBundleShortVersionString", str(plist)],
            capture_output=True, text=True, check=True,
        ).stdout.strip()

    def test_fresh_install_when_piped_to_bash(self):
        self.publish("0.2.1")
        result = self.run_install(piped=True)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertTrue(os.access(self.apps / "Mference.app/Contents/MacOS/Mference", os.X_OK))
        self.assertEqual(self.installed_version(), "0.2.1")
        self.assertIn("installed Mference 0.2.1", result.stdout)

    def test_existing_app_goes_to_the_trash(self):
        self.publish("0.2.0")
        self.assertEqual(self.run_install().returncode, 0)
        self.publish("0.2.1")
        result = self.run_install()
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(self.installed_version(), "0.2.1")
        trashed = list((self.home / ".Trash").glob("Mference *.app"))
        self.assertEqual(len(trashed), 1)
        self.assertTrue((trashed[0] / "Contents/MacOS/Mference").exists())

    def test_checksum_mismatch_installs_nothing(self):
        self.publish("0.2.0")
        self.assertEqual(self.run_install().returncode, 0)
        self.publish("0.2.1", checksum="0" * 64)
        result = self.run_install()
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("checksum mismatch", result.stderr)
        self.assertEqual(self.installed_version(), "0.2.0")
        self.assertFalse((self.home / ".Trash").exists())

    def test_missing_release_fails_cleanly(self):
        result = self.run_install()
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("download failed", result.stderr)
        self.assertFalse((self.apps / "Mference.app").exists())

    def test_disk_image_without_the_app_installs_nothing(self):
        other = self.tmp / "other"
        other.mkdir()
        (other / "README").write_text("not an app\n")
        self.publish_folder(other)
        result = self.run_install()
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("does not hold Mference.app", result.stderr)
        self.assertFalse((self.apps / "Mference.app").exists())

    def test_disk_image_is_unmounted_afterwards(self):
        self.publish("0.2.1")
        self.assertEqual(self.run_install().returncode, 0)
        mounts = subprocess.run(["mount"], capture_output=True, text=True, check=True).stdout
        self.assertNotIn(str(self.tmp), mounts)
        self.assertNotIn("mference-install.", mounts)


RELEASE = REPO / "App" / "Scripts" / "release_unsigned.sh"


class ReleaseUnsignedArgumentTests(unittest.TestCase):
    """Prerequisite checks that stop before anything is built."""

    def run_release(self, *args: str) -> subprocess.CompletedProcess:
        return subprocess.run(["bash", str(RELEASE), *args], capture_output=True, text=True)

    def test_version_must_look_like_semver(self):
        result = self.run_release("0.2")
        self.assertEqual(result.returncode, 64)
        self.assertIn("must look like", result.stderr)

    def test_version_must_match_info_plist(self):
        result = self.run_release("99.0.0", "--no-build")
        self.assertEqual(result.returncode, 65)
        self.assertIn("not 99.0.0", result.stderr)

    def test_unknown_flag_is_refused(self):
        result = self.run_release("0.2.1", "--sign")
        self.assertEqual(result.returncode, 64)


if __name__ == "__main__":
    unittest.main()
