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
        env={**{k: v for k, v in os.environ.items()
                 if k not in ("MFERENCE_SIGN_IDENTITY", "MFERENCE_TEAM_ID")}, **(env or {})},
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

    def test_publish_refuses_an_existing_build(self):
        result = run(RELEASE, plist_version(), "--no-build", "--publish")
        self.assertEqual(result.returncode, 64)
        self.assertIn("--publish needs a fresh build", result.stderr)

    def test_team_is_not_taken_from_the_environment(self):
        env = self._fake_tools(
            '  1) AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA '
            '"Developer ID Application: Someone Else (6R6VK2SXMK)"\n'
            '     1 valid identities found')
        env["MFERENCE_TEAM_ID"] = "6R6VK2SXMK"
        result = self._check(env)
        self.assertEqual(result.returncode, 78)
        self.assertIn("(WJG99LR2KK)", result.stderr)
        self.assertNotIn("✓ signing identity", result.stdout)

    def _fake_tools(self, identities):
        """A PATH whose `security` lists `identities` and whose `xcrun`
        fails, so no check reaches the keychain or Apple."""
        import tempfile
        tmp = Path(tempfile.mkdtemp())
        self.addCleanup(lambda: subprocess.run(["rm", "-rf", str(tmp)]))
        (tmp / "security").write_text(
            "#!/bin/sh\ncat <<'EOF'\n" + identities + "\nEOF\n")
        (tmp / "xcrun").write_text("#!/bin/sh\nexit 1\n")
        for tool in ("security", "xcrun"):
            (tmp / tool).chmod(0o755)
        return {"PATH": f"{tmp}:{os.environ['PATH']}"}

    def _check(self, env, published_build=None):
        """`release.sh <Info.plist version> --check` in a throwaway, committed
        copy of the repository whose site/appcast.xml lists `published_build`
        (default: one below Info.plist's CFBundleVersion). The live feed is
        not used: right after each release it lists the build Info.plist
        still carries, and the CFBundleVersion guard stops the run before
        the checks a test is after."""
        import shutil
        import tempfile
        tmp = Path(tempfile.mkdtemp(prefix="mference-check-test."))
        self.addCleanup(shutil.rmtree, tmp, ignore_errors=True)
        root = tmp / "repo"
        (root / "App" / "Scripts").mkdir(parents=True)
        shutil.copy(RELEASE, root / "App" / "Scripts" / "release.sh")
        (root / "App" / "Resources").mkdir()
        shutil.copy(APP_DIR / "Resources" / "Info.plist", root / "App" / "Resources" / "Info.plist")
        with open(APP_DIR / "Resources" / "Info.plist", "rb") as handle:
            build = int(plistlib.load(handle)["CFBundleVersion"])
        if published_build is None:
            published_build = build - 1
        (root / "site").mkdir()
        (root / "site" / "appcast.xml").write_text(
            '<rss xmlns:sparkle="http://www.andymatuschak.org/xml-namespaces/sparkle"><channel><item>\n'
            f'<sparkle:version>{published_build}</sparkle:version>\n</item></channel></rss>\n')
        git_env = {k: v for k, v in os.environ.items() if not k.startswith("GIT_")}
        git = ["git", "-C", str(root), "-c", "user.name=test", "-c", "user.email=test@example.invalid",
               "-c", "commit.gpgsign=false"]
        subprocess.run(["git", "init", "-q", str(root)], check=True, env=git_env)
        subprocess.run([*git, "add", "-A"], check=True, env=git_env)
        subprocess.run([*git, "commit", "-q", "-m", "fixture"], check=True, env=git_env)
        clean = {k: v for k, v in os.environ.items()
                 if not k.startswith("GIT_") and k not in ("MFERENCE_SIGN_IDENTITY", "MFERENCE_TEAM_ID")}
        return subprocess.run(["/bin/bash", str(root / "App" / "Scripts" / "release.sh"), plist_version(), "--check"],
                              capture_output=True, text=True, timeout=60, env={**clean, **env})

    def test_build_number_must_be_above_the_published_one(self):
        env = self._fake_tools('     0 valid identities found')
        with open(APP_DIR / "Resources" / "Info.plist", "rb") as handle:
            build = int(plistlib.load(handle)["CFBundleVersion"])
        result = self._check(env, published_build=build)
        self.assertEqual(result.returncode, 65)
        self.assertIn(f"CFBundleVersion {build} is not above {build}", result.stderr)
        # Stopped before the git and keychain checks.
        self.assertNotIn("clean tree", result.stdout)
        self.assertNotIn("Developer ID Application", result.stderr)

    def test_build_number_above_the_published_one_goes_on_to_the_keychain(self):
        env = self._fake_tools('     0 valid identities found')
        result = self._check(env)
        self.assertEqual(result.returncode, 78)
        self.assertNotIn("CFBundleVersion", result.stderr)
        self.assertIn("Developer ID Application", result.stderr)

    def test_refuses_a_developer_id_of_another_team(self):
        env = self._fake_tools(
            '  1) AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA '
            '"Developer ID Application: Someone Else (6R6VK2SXMK)"\n'
            '     1 valid identities found')
        result = self._check(env)
        self.assertEqual(result.returncode, 78)
        self.assertIn("(WJG99LR2KK)", result.stderr)
        self.assertNotIn("✓ signing identity", result.stdout)

    def test_refuses_an_explicit_identity_of_another_team(self):
        env = self._fake_tools(
            '  1) AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA '
            '"Developer ID Application: Someone Else (6R6VK2SXMK)"\n'
            '  2) BBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBB '
            '"Developer ID Application: Neelanjan Mitra (WJG99LR2KK)"\n'
            '     2 valid identities found')
        env["MFERENCE_SIGN_IDENTITY"] = "AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA"
        result = self._check(env)
        self.assertEqual(result.returncode, 78)
        self.assertIn("MFERENCE_SIGN_IDENTITY", result.stderr)
        self.assertNotIn("✓ signing identity", result.stdout)

    def test_identity_by_name_is_refused_even_a_matching_fragment(self):
        env = self._fake_tools(
            '  1) BBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBB '
            '"Developer ID Application: Neelanjan Mitra (WJG99LR2KK)"\n'
            '     1 valid identities found')
        for value in ("Mitra", "Developer ID Application: Neelanjan Mitra (WJG99LR2KK)"):
            env["MFERENCE_SIGN_IDENTITY"] = value
            result = self._check(env)
            self.assertEqual(result.returncode, 78, value)
            self.assertIn("not the SHA-1", result.stderr)
            self.assertNotIn("✓ signing identity", result.stdout)

    def test_identity_by_lowercase_sha1_is_accepted(self):
        env = self._fake_tools(
            '  1) BBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBB '
            '"Developer ID Application: Neelanjan Mitra (WJG99LR2KK)"\n'
            '     1 valid identities found')
        env["MFERENCE_SIGN_IDENTITY"] = "b" * 40
        result = self._check(env)
        self.assertIn("✓ signing identity Developer ID Application: Neelanjan Mitra (WJG99LR2KK)", result.stdout)

    def test_picks_the_mference_team_identity(self):
        env = self._fake_tools(
            '  1) AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA '
            '"Developer ID Application: Someone Else (6R6VK2SXMK)"\n'
            '  2) BBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBB '
            '"Developer ID Application: Neelanjan Mitra (WJG99LR2KK)"\n'
            '     2 valid identities found')
        result = self._check(env)
        self.assertIn("✓ signing identity Developer ID Application: Neelanjan Mitra (WJG99LR2KK)",
                      result.stdout)
        # The fake xcrun fails, so the notary check stops the run.
        self.assertEqual(result.returncode, 78)
        self.assertIn("notarytool profile", result.stderr)

    def test_leading_v_is_accepted(self):
        result = run(RELEASE, "v999.0.0", "--check")
        self.assertEqual(result.returncode, 65)
        self.assertIn("not 999.0.0", result.stderr)


class ReleaseSparkleTests(unittest.TestCase):
    """The Sparkle half of release.sh: flags and the appcast step's guards."""

    def channel(self, *args):
        result = run(RELEASE, *args, env={"MFERENCE_RELEASE_PRINT_CHANNEL": "1"})
        self.assertEqual(result.returncode, 0, result.stderr)
        return result.stdout.strip()

    def test_stable_releases_roll_out_in_phases(self):
        self.assertEqual(self.channel("0.3.0"), "[--phased-rollout-interval][86400]")

    def test_prereleases_go_to_the_beta_channel(self):
        self.assertEqual(self.channel("0.3.0-beta.1"), "[--channel][beta]")

    def test_critical_skips_the_phases_for_every_older_version(self):
        # An empty argument, not two quote characters.
        self.assertEqual(self.channel("0.3.1", "--critical"), "[--critical-update-version][]")

    def test_help_names_the_appcast_steps(self):
        result = run(RELEASE, "--help")
        self.assertIn("--install-appcast", result.stdout)
        self.assertIn("generate_keys", result.stdout)
        self.assertIn("Mference-<version>.zip", result.stdout)

    def test_critical_is_refused_for_a_prerelease(self):
        # A critical item has no channel: a beta would reach every copy.
        result = run(RELEASE, "0.3.0-beta.1", "--critical", env={"MFERENCE_RELEASE_PRINT_CHANNEL": "1"})
        self.assertEqual(result.returncode, 64)
        self.assertIn("--critical is for stable versions", result.stderr)

    def test_install_appcast_needs_a_built_release(self):
        version = plist_version()
        out = APP_DIR / "build" / "release" / version / "appcast.xml"
        if out.exists():
            self.skipTest("a release of this version is built here")
        result = run(RELEASE, version, "--install-appcast")
        self.assertEqual(result.returncode, 66)
        self.assertIn("build the release first", result.stderr)

    def test_script_refuses_an_unsigned_appcast_item(self):
        text = RELEASE.read_text()
        self.assertIn('sparkle:edSignature="', text)
        self.assertIn("--maximum-deltas 0", text)

    def test_release_notes_are_embedded_in_the_appcast_item(self):
        # An HTML file named like the zip is the item's release notes;
        # embedding them leaves no file to host beside the zip.
        text = RELEASE.read_text()
        self.assertIn('RELEASE_NOTES_HTML="$RELEASE_NOTES_DIR/$version.html"', text)
        self.assertIn('"$APPCAST_DIR/${ZIP_NAME%.zip}.html"', text)
        self.assertIn("--embed-release-notes", text)
        self.assertIn("has no release notes", text)
        # Checked in the new item only: earlier items carry notes of their own.
        self.assertIn('grep -q "<description" <<<"$new_item"', text)

    def test_this_version_has_release_notes_for_sparkle(self):
        # Sparkle's update window shows them as what's new: an HTML fragment,
        # which generate_appcast embeds only without DOCTYPE or <body>.
        notes = APP_DIR / "ReleaseNotes" / f"{plist_version()}.html"
        self.assertTrue(notes.is_file(), f"{notes} is missing")
        html = notes.read_text()
        self.assertNotIn("<!doctype", html.lower())
        self.assertNotIn("<body", html.lower())
        self.assertIn("<li>", html)


class InfoPlistSparkleTests(unittest.TestCase):
    def info(self):
        with open(APP_DIR / "Resources" / "Info.plist", "rb") as handle:
            return plistlib.load(handle)

    def test_feed_and_quiet_defaults(self):
        info = self.info()
        self.assertEqual(info["SUFeedURL"], "https://neelm0906.github.io/Mference/appcast.xml")
        self.assertIs(info["SUEnableAutomaticChecks"], False)
        self.assertIs(info["SUEnableSystemProfiling"], False)
        self.assertIs(info["SUAutomaticallyUpdate"], False)
        self.assertIs(info["SUVerifyUpdateBeforeExtraction"], True)
        self.assertRegex(info["CFBundleVersion"], r"^[0-9]+$")

    def test_public_ed_key_is_an_ed25519_key(self):
        # Without it every update is refused; 32 bytes, base64.
        import base64
        key = self.info()["SUPublicEDKey"]
        self.assertEqual(len(base64.b64decode(key, validate=True)), 32)


class InstallAppcastTests(unittest.TestCase):
    """--install-appcast in a throwaway repository with a fake curl serving
    the "hosted" zip: nothing reaches GitHub."""

    def setUp(self):
        import hashlib
        import shutil
        import tempfile
        self.tmp = Path(tempfile.mkdtemp(prefix="mference-appcast-test."))
        self.addCleanup(shutil.rmtree, self.tmp, ignore_errors=True)
        root = self.tmp / "repo"
        (root / "App" / "Scripts").mkdir(parents=True)
        shutil.copy(RELEASE, root / "App" / "Scripts" / "release.sh")
        (root / "App" / "Resources").mkdir()
        shutil.copy(APP_DIR / "Resources" / "Info.plist", root / "App" / "Resources" / "Info.plist")
        (root / "site").mkdir()
        self.site = root / "site" / "appcast.xml"
        self.site.write_text("<rss><channel></channel></rss>\n")
        self.version = plist_version()
        out = root / "App" / "build" / "release" / self.version
        out.mkdir(parents=True)
        zip_url = f"https://github.com/NeelM0906/Mference/releases/download/v{self.version}/Mference-{self.version}.zip"
        self.new_feed = f'<rss><channel><item><enclosure url="{zip_url}" sparkle:edSignature="x"/></item></channel></rss>\n'
        (out / "appcast.xml").write_text(self.new_feed)
        built_zip = b"the zip this build signed"
        sha = lambda data: hashlib.sha256(data).hexdigest()
        (out / "RELEASE.txt").write_text(
            f"fresh_build=1\nsparkle_zip_sha256={sha(built_zip)}\nsite_appcast_sha256={sha(self.site.read_bytes())}\n")
        self.release_txt = out / "RELEASE.txt"
        self.hosted = self.tmp / "hosted.zip"
        self.hosted.write_bytes(built_zip)
        self.script = root / "App" / "Scripts" / "release.sh"
        bin_dir = self.tmp / "bin"
        bin_dir.mkdir()
        (bin_dir / "curl").write_text(
            '#!/bin/sh\nout=""\nwhile [ $# -gt 0 ]; do case "$1" in -o) out="$2"; shift 2 ;; *) shift ;; esac; done\n'
            f'[ -z "$out" ] || [ "$out" = /dev/null ] || cat "{self.hosted}" > "$out"\nprintf 200\n')
        (bin_dir / "curl").chmod(0o755)
        self.path = f"{bin_dir}:{os.environ['PATH']}"

    def install(self):
        return subprocess.run(["/bin/bash", str(self.script), self.version, "--install-appcast"],
                              env=dict(os.environ, PATH=self.path), capture_output=True, text=True, timeout=60)

    def test_matching_zip_and_unchanged_feed_install_the_appcast(self):
        result = self.install()
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(self.site.read_text(), self.new_feed)

    def test_a_hosted_zip_from_another_build_is_refused(self):
        self.hosted.write_bytes(b"a zip from an earlier --publish")
        old = self.site.read_text()
        result = self.install()
        self.assertEqual(result.returncode, 65)
        self.assertIn("is not the one this appcast signs", result.stderr)
        self.assertEqual(self.site.read_text(), old)

    def test_a_no_build_release_never_reaches_installed_copies(self):
        # --no-build packages whatever binary .build holds, from any commit.
        self.release_txt.write_text(self.release_txt.read_text().replace("fresh_build=1", "fresh_build=0"))
        old = self.site.read_text()
        result = self.install()
        self.assertEqual(result.returncode, 65)
        self.assertIn("--no-build", result.stderr)
        self.assertEqual(self.site.read_text(), old)

    def test_a_feed_changed_since_the_build_is_not_overwritten(self):
        pulled = "<rss><channel><!-- 0.3.0 pulled --></channel></rss>\n"
        self.site.write_text(pulled)
        result = self.install()
        self.assertEqual(result.returncode, 65)
        self.assertIn("site/appcast.xml changed since", result.stderr)
        self.assertEqual(self.site.read_text(), pulled)


class ReleaseBuildTests(unittest.TestCase):
    """release.sh in a throwaway repository with a fake bundle.sh, codesign,
    security and xcrun: nothing is built, signed or sent to Apple."""

    def setUp(self):
        import shutil
        import tempfile
        self.tmp = Path(tempfile.mkdtemp(prefix="mference-release-test."))
        self.addCleanup(shutil.rmtree, self.tmp, ignore_errors=True)
        self.root = self.tmp / "repo"
        scripts = self.root / "App" / "Scripts"
        scripts.mkdir(parents=True)
        shutil.copy(RELEASE, scripts / "release.sh")
        (self.root / "App" / "Resources").mkdir()
        shutil.copy(APP_DIR / "Resources" / "Info.plist", self.root / "App" / "Resources" / "Info.plist")
        (self.root / "NOTES").write_text("one\n")
        (self.root / ".gitignore").write_text("App/build/\nApp/.build/\n")
        # Sparkle's tools, as `swift package resolve` leaves them; the
        # keychain's key is the one the fixture's Info.plist carries.
        self.sparkle_key = "A" * 43 + "="
        subprocess.run(["/usr/libexec/PlistBuddy", "-c", "Delete :SUPublicEDKey",
                        str(self.root / "App/Resources/Info.plist")], capture_output=True)
        subprocess.run(["/usr/libexec/PlistBuddy", "-c", f"Add :SUPublicEDKey string {self.sparkle_key}",
                        str(self.root / "App/Resources/Info.plist")], check=True)
        sparkle_bin = self.root / "App/.build/artifacts/sparkle/Sparkle/bin"
        sparkle_bin.mkdir(parents=True)
        self.keychain_key = sparkle_bin / "keychain_key"
        self.keychain_key.write_text(self.sparkle_key + "\n")
        for name, text in {
            "generate_keys": f'#!/bin/sh\n[ "$1" = -p ] && cat "{self.keychain_key}"\n',
            "generate_appcast": "#!/bin/sh\nexit 1\n",
        }.items():
            (sparkle_bin / name).write_text(text)
            (sparkle_bin / name).chmod(0o755)
        self.bin = self.tmp / "bin"
        self.bin.mkdir()
        self.xcrun_log = self.tmp / "xcrun.log"
        tools = {
            "security": '#!/bin/sh\necho \'  1) BBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBB '
                        '"Developer ID Application: Neelanjan Mitra (WJG99LR2KK)"\'\n',
            "xcrun": f'#!/bin/sh\necho "$@" >> "{self.xcrun_log}"\nexit 0\n',
            "codesign": '#!/bin/sh\ncase "$1" in -dvv) echo TeamIdentifier=WJG99LR2KK >&2 ;; esac\nexit 0\n',
        }
        for name, text in tools.items():
            (self.bin / name).write_text(text)
            (self.bin / name).chmod(0o755)

    def commit_fixture(self, bundle_script):
        bundle = self.root / "App" / "Scripts" / "bundle.sh"
        bundle.write_text(bundle_script)
        bundle.chmod(0o755)
        self.env = {k: v for k, v in os.environ.items()
                    if not k.startswith("GIT_") and k not in ("MFERENCE_SIGN_IDENTITY", "MFERENCE_TEAM_ID")}
        self.git = ["git", "-C", str(self.root), "-c", "user.name=test", "-c", "user.email=test@example.invalid",
                    "-c", "commit.gpgsign=false"]
        subprocess.run(["git", "init", "-q", str(self.root)], check=True, env=self.env)
        subprocess.run([*self.git, "add", "-A"], check=True, env=self.env)
        subprocess.run([*self.git, "commit", "-q", "-m", "fixture"], check=True, env=self.env)

    MAKE_APP = """app_dir="$(cd "$(dirname "$0")/.." && pwd)"
mkdir -p "$app_dir/build/Mference.app/Contents"
cp "$app_dir/Resources/Info.plist" "$app_dir/build/Mference.app/Contents/Info.plist"
"""

    def run_release(self):
        return subprocess.run(["/bin/bash", str(self.root / "App/Scripts/release.sh"), plist_version()],
                              env=dict(self.env, PATH=f"{self.bin}:{os.environ['PATH']}"),
                              capture_output=True, text=True, timeout=120)

    def test_tree_edited_during_the_build_stops_before_notarizing(self):
        self.commit_fixture("#!/bin/bash\nset -eu\n" + self.MAKE_APP + 'echo two >> "$app_dir/../NOTES"\n')
        result = self.run_release()
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("changed during the build", result.stderr)
        self.assertNotIn("submit", self.xcrun_log.read_text())

    def test_commit_made_during_the_build_stops_before_notarizing(self):
        self.commit_fixture("#!/bin/bash\nset -eu\n" + self.MAKE_APP
                            + 'cd "$app_dir/.." && echo two >> NOTES && git -c user.name=t -c user.email=t@e.invalid '
                              '-c commit.gpgsign=false commit -qam during\n')
        result = self.run_release()
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("changed during the build", result.stderr)
        self.assertNotIn("submit", self.xcrun_log.read_text())

    def test_a_key_other_than_the_keychains_stops_before_building(self):
        self.commit_fixture("#!/bin/bash\nset -eu\n" + self.MAKE_APP)
        self.keychain_key.write_text("B" * 43 + "=\n")
        result = self.run_release()
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("installed copies would refuse this update", result.stderr)
        self.assertFalse((self.root / "App/build/Mference.app").exists())


class BundleDeveloperIDTests(unittest.TestCase):
    def test_dev_build_cannot_overwrite_mference(self):
        import tempfile
        with tempfile.TemporaryDirectory() as dest:
            info = Path(dest) / "Mference.app/Contents/Info.plist"
            info.parent.mkdir(parents=True)
            original = plistlib.dumps({"CFBundleIdentifier": "ai.mference.app"})
            info.write_bytes(original)
            result = run(BUNDLE, "--no-build", "--copy-to", dest, env={"MFERENCE_SIGN_IDENTITY": "-"})
            self.assertEqual(result.returncode, 78, result.stderr)
            self.assertIn("cannot replace", result.stderr)
            self.assertEqual(info.read_bytes(), original)
            self.assertFalse((Path(dest) / "COMMIT").exists())

    def test_bundle_rejects_other_teams_before_building(self):
        import tempfile
        with tempfile.TemporaryDirectory() as tools:
            security = Path(tools) / "security"
            security.write_text("#!/bin/sh\necho '  1) AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA "
                                "\"Developer ID Application: Other (6R6VK2SXMK)\"'\n")
            security.chmod(0o755)
            result = run(BUNDLE, "--developer-id", "--no-build", env={"PATH": f"{tools}:/usr/bin:/bin"})
            self.assertEqual(result.returncode, 78, result.stderr)
            self.assertIn("Developer ID Application", result.stderr)

    def test_standalone_installer_and_release_require_same_identity(self):
        def requirement(script):
            return next(line.strip() for line in script.read_text().splitlines()
                        if line.strip().startswith("mference_requirement="))
        expected = requirement(BUNDLE)
        self.assertIn('identifier "ai.mference.app"', expected)
        self.assertIn('certificate leaf[subject.OU] = WJG99LR2KK', expected)
        self.assertEqual(expected, requirement(APP_DIR.parent / "install.sh"))

    def test_developer_id_refuses_ad_hoc_before_building(self):
        result = run(BUNDLE, "--developer-id", env={"MFERENCE_SIGN_IDENTITY": "-"})
        self.assertEqual(result.returncode, 78)
        self.assertIn("Developer ID Application", result.stderr)
        self.assertNotIn("Compiling", result.stdout + result.stderr)

    def test_unknown_flag(self):
        self.assertEqual(run(BUNDLE, "--notarize").returncode, 64)


if __name__ == "__main__":
    unittest.main()
