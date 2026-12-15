"""Tests for install.sh, the one-line curl | bash installer, for the
prerequisite checks of App/Scripts/release_unsigned.sh, and for
App/Scripts/publish_release_assets.sh.

Model-free and offline: each installer test builds a fake Mference.app, puts
it in a disk image with hdiutil, serves it through a file:// base URL, and
installs into a temporary directory. The old copy goes to a fake Trash under a
temporary HOME through MFERENCE_INSTALL_TRASH_CMD, never the real one. The
publish tests put a fake `gh` first on PATH and read the calls it logged. Run
with:

    python3 App/Scripts/tests/test_install_script.py
"""

from __future__ import annotations

import hashlib
import json
import os
import pathlib
import shutil
import subprocess
import tempfile
import unittest

REPO = pathlib.Path(__file__).resolve().parents[3]
INSTALL = REPO / "install.sh"

# Stands in for /usr/bin/trash: moves each argument into $HOME/.Trash, adding
# " 2", " 3", ... on a name collision, the way the Finder does.
FAKE_TRASH = """#!/bin/bash
set -eu
mkdir -p "$HOME/.Trash"
for item in "$@"; do
    name="$(basename "$item")"; stem="${name%.app}"; dest="$HOME/.Trash/$name"; n=2
    while [[ -e "$dest" ]]; do dest="$HOME/.Trash/$stem $n.app"; n=$((n + 1)); done
    mv "$item" "$dest"
done
"""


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
        '<key>CFBundleIdentifier</key><string>ai.mference.app</string>'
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
        # A space, so a command the installer prints must quote the path.
        self.apps = self.tmp / "My Applications"
        self.home = self.tmp / "home"
        self.home.mkdir()
        self.cwd = self.tmp / "cwd"
        self.cwd.mkdir()
        self.trash_cmd = self.tmp / "fake-trash"
        self.trash_cmd.write_text(FAKE_TRASH)
        self.trash_cmd.chmod(0o755)
        self.bin = self.tmp / "bin"
        # These fixtures contain a shell script, not a signed executable.
        self.fake_tool("codesign", """#!/bin/bash
case "$1" in
    -d) echo 'designated => identifier "ai.mference.app" and anchor apple generic' >&2 ;;
    --verify) [[ "$*" == *'-R=identifier "ai.mference.app" and anchor apple generic'* ]] ;;
    *) exit 1 ;;
esac
""")

    def fake_tool(self, name: str, script: str) -> None:
        """Puts an executable `name` first on the installer's PATH."""
        self.bin.mkdir(exist_ok=True)
        tool = self.bin / name
        tool.write_text(script)
        tool.chmod(0o755)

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

    def run_install(self, piped: bool = False, **extra_env: str) -> subprocess.CompletedProcess:
        # /bin/bash, the bash 3.2 a stock Mac runs `curl | bash` with, from a
        # throwaway working directory, never the checkout.
        env = dict(os.environ)
        env.update(
            HOME=str(self.home),
            MFERENCE_INSTALL_BASE_URL=self.release.as_uri(),
            MFERENCE_INSTALL_DIR=str(self.apps),
            MFERENCE_INSTALL_TRASH_CMD=str(self.trash_cmd),
            **extra_env,
        )
        if self.bin.exists():
            env["PATH"] = f"{self.bin}:{env['PATH']}"
        if piped:
            return subprocess.run(["/bin/bash"], input=INSTALL.read_text(), env=env, cwd=self.cwd,
                                  capture_output=True, text=True)
        return subprocess.run(["/bin/bash", str(INSTALL)], env=env, cwd=self.cwd,
                              capture_output=True, text=True)

    def test_unusable_tmpdir_stops_and_removes_nothing_else(self):
        self.publish("0.2.1")
        canary = self.cwd / "keep-me"
        canary.write_text("the folder the installer was started from\n")
        result = self.run_install(TMPDIR=str(self.tmp / "no-such-tmp"))
        self.assertNotEqual(result.returncode, 0)
        self.assertTrue(canary.exists(), "the installer removed the directory it was started from")
        self.assertFalse((self.apps / "Mference.app").exists())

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
        trashed = list((self.home / ".Trash").glob("Mference*.app"))
        self.assertEqual(len(trashed), 1)
        self.assertTrue((trashed[0] / "Contents/MacOS/Mference").exists())
        self.assertEqual(self.leftover_staging(), [])

    def test_wrong_team_or_unsigned_download_is_refused(self):
        self.publish("0.2.1")
        self.fake_tool("codesign", "#!/bin/bash\nexit 1\n")
        result = self.run_install(piped=True)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("invalid Mference Standard signature", result.stderr)
        self.assertFalse((self.apps / "Mference.app").exists())
        self.assertEqual(self.leftover_staging(), [])

    def test_upgrade_requires_the_installed_apps_designated_requirement(self):
        self.publish("0.2.0")
        self.assertEqual(self.run_install().returncode, 0)
        self.publish("0.2.1")
        for requirement in ('designated => identifier "older build"', '# designated => cdhash H"1234"', ''):
            with self.subTest(requirement=requirement):
                self.fake_tool("codesign", f"""#!/bin/bash
if [[ "$1" == -d ]]; then echo '{requirement}' >&2; exit 0; fi
[[ "$*" == *WJG99LR2KK* ]]
""")
                result = self.run_install(piped=True)
                self.assertNotEqual(result.returncode, 0)
                self.assertIn("signing identity", result.stderr)
                self.assertEqual(self.installed_version(), "0.2.0")
                self.assertFalse((self.home / ".Trash").exists())
                self.assertEqual(self.leftover_staging(), [])

    def test_local_preview_cannot_replace_standard(self):
        self.publish("0.2.0")
        self.assertEqual(self.run_install().returncode, 0)
        preview = self.tmp / "preview"
        plist = make_app(preview, "0.2.1") / "Contents/Info.plist"
        plist.write_text(plist.read_text().replace("ai.mference.app", "ai.mference.app.dev"))
        self.publish_folder(preview)
        result = self.run_install()
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("preview cannot replace Standard", result.stderr)
        self.assertEqual(self.installed_version(), "0.2.0")
        self.assertEqual(self.leftover_staging(), [])

    def test_two_upgrades_keep_both_old_copies_in_the_trash(self):
        for version in ("0.2.0", "0.2.1", "0.2.2"):
            self.publish(version)
            result = self.run_install()
            self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(self.installed_version(), "0.2.2")
        trashed = sorted((self.home / ".Trash").glob("Mference*.app"))
        self.assertEqual(len(trashed), 2)
        for old in trashed:
            self.assertTrue((old / "Contents/MacOS/Mference").exists())

    def test_old_app_stays_when_the_trash_refuses_it(self):
        self.publish("0.2.0")
        self.assertEqual(self.run_install().returncode, 0)
        self.trash_cmd.write_text("#!/bin/bash\necho 'trash: not allowed' >&2\nexit 1\n")
        self.publish("0.2.1")
        result = self.run_install()
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("Trash", result.stderr)
        self.assertEqual(self.installed_version(), "0.2.0")
        self.assertEqual(self.leftover_staging(), [])

    def test_without_a_trash_command_old_copies_move_into_home_trash(self):
        self.trash_cmd = self.tmp / "no-such-trash-command"
        for version in ("0.2.0", "0.2.1", "0.2.2"):
            self.publish(version)
            result = self.run_install()
            self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(self.installed_version(), "0.2.2")
        self.assertEqual(len(list((self.home / ".Trash").glob("Mference*.app"))), 2)
        self.assertEqual(self.leftover_staging(), [])

    def leftover_staging(self) -> list:
        return [p.name for p in self.apps.iterdir() if p.name != "Mference.app"]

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
        # The EXIT trap unmounted the image although main stopped early.
        self.assertNotIn("mference-install.", self.mounts())

    def test_disk_image_is_unmounted_afterwards(self):
        self.publish("0.2.1")
        self.assertEqual(self.run_install().returncode, 0)
        self.assertNotIn("mference-install.", self.mounts())

    def test_rosetta_terminal_on_apple_silicon_installs(self):
        # A Terminal running under Rosetta reports x86_64 from `uname -m`;
        # the hardware is still Apple silicon.
        self.fake_tool("uname", '#!/bin/bash\nif [[ "$1" == "-m" ]]; then echo x86_64; else exec /usr/bin/uname "$@"; fi\n')
        self.publish("0.2.1")
        result = self.run_install()
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(self.installed_version(), "0.2.1")

    def test_intel_mac_is_refused(self):
        self.fake_tool("sysctl", '#!/bin/bash\nif [[ "$*" == *hw.optional.arm64* ]]; then echo 0; else exec /usr/sbin/sysctl "$@"; fi\n')
        self.publish("0.2.1")
        result = self.run_install()
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("Apple silicon", result.stderr)
        self.assertFalse((self.apps / "Mference.app").exists())

    def test_kept_copy_message_gives_a_command_that_finishes_the_install(self):
        self.publish("0.2.0")
        self.assertEqual(self.run_install().returncode, 0)
        # The old copy goes to the Trash, then the final rename fails.
        self.fake_tool("mv", '#!/bin/bash\ncase "$1" in *.installing.*) echo "mv: denied" >&2; exit 1;; esac\nexec /bin/mv "$@"\n')
        self.publish("0.2.1")
        result = self.run_install()
        self.assertNotEqual(result.returncode, 0)
        lines = [line for line in result.stderr.splitlines() if "run: mv " in line]
        self.assertEqual(len(lines), 1, result.stderr)
        command = lines[0].split("run: ", 1)[1]
        self.assertIn(".Mference.app.installing.", command)
        finished = subprocess.run(["/bin/bash", "-c", command], capture_output=True, text=True)
        self.assertEqual(finished.returncode, 0, finished.stderr)
        self.assertEqual(self.installed_version(), "0.2.1")
        self.assertEqual(self.leftover_staging(), [])

    def test_stopped_while_the_old_copy_is_trashed_gives_no_mv_into_it(self):
        # Ctrl-C (here SIGTERM) while the old copy is going to the Trash: it
        # is still installed, so the message must not offer an mv that would
        # put the new copy inside it.
        self.publish("0.2.0")
        self.assertEqual(self.run_install().returncode, 0)
        self.trash_cmd.write_text("#!/bin/bash\nkill -TERM $PPID\nsleep 1\nexit 1\n")
        self.publish("0.2.1")
        result = self.run_install()
        self.assertNotEqual(result.returncode, 0)
        self.assertNotIn("run: mv", result.stderr)
        self.assertIn("still installed", result.stderr)
        self.assertEqual(self.installed_version(), "0.2.0")
        # The old copy is intact, so the hidden new one is not left behind.
        self.assertEqual(self.leftover_staging(), [])
        self.assertNotIn("mference-install.", self.mounts())

    def test_terminal_closed_while_the_old_copy_is_trashed_keeps_the_new_one(self):
        # SIGTERM (or SIGHUP, a closed Terminal window) arrives while the
        # Trash is still moving the old copy, which then leaves. The cleanup
        # must wait for it, and keep the new copy with the command that
        # finishes the install, not delete it as if the old one had stayed.
        self.publish("0.2.0")
        self.assertEqual(self.run_install().returncode, 0)
        self.trash_cmd.write_text("#!/bin/bash\nkill -TERM $PPID\nsleep 1\n" + FAKE_TRASH.split("\n", 1)[1])
        self.publish("0.2.1")
        result = self.run_install()
        self.assertNotEqual(result.returncode, 0)
        self.assertEqual(len(list((self.home / ".Trash").glob("Mference*.app"))), 1)
        self.assertEqual(len(self.leftover_staging()), 1, result.stderr)
        self.assertIn("run: mv", result.stderr)

    def test_cleanup_unmounts_even_when_the_half_copy_cannot_be_removed(self):
        # A copy that fails partway and leaves a read-only folder behind, so
        # the cleanup's rm -rf of the staged copy fails too.
        self.fake_tool("ditto", (
            '#!/bin/bash\n/usr/bin/ditto "$@" || exit 1\n'
            'mkdir -p "$2/Contents/locked" && touch "$2/Contents/locked/file" && chmod 555 "$2/Contents/locked"\n'
            'echo "ditto: copy failed" >&2; exit 1\n'
        ))
        work_tmp = self.tmp / "work-tmp"
        work_tmp.mkdir()
        self.addCleanup(self.force_detach_under, work_tmp)
        self.addCleanup(self.unlock_under, self.apps)
        self.publish("0.2.1")
        result = self.run_install(TMPDIR=str(work_tmp))
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("could not copy", result.stderr)
        self.assertNotIn("mference-install.", self.mounts())
        self.assertEqual(list(work_tmp.iterdir()), [], "the work folder was left behind")

    @staticmethod
    def unlock_under(root: pathlib.Path) -> None:
        if root.exists():
            subprocess.run(["chmod", "-R", "u+w", str(root)], check=False)

    @classmethod
    def force_detach_under(cls, root: pathlib.Path) -> None:
        physical = str(root.resolve())
        for line in cls.mounts().splitlines():
            if " on " in line and physical in line:
                point = line.split(" on ", 1)[1].rsplit(" (", 1)[0]
                subprocess.run(["hdiutil", "detach", "-force", "-quiet", point], check=False)

    @staticmethod
    def mounts() -> str:
        return subprocess.run(["mount"], capture_output=True, text=True, check=True).stdout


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

    def test_publish_is_retired_for_signed_releases(self):
        # Releases are Developer ID signed from 0.2.2 on (release.sh); an
        # unsigned upload would replace a notarized DMG on the same release.
        for args in (("--publish",), ("--no-build", "--publish")):
            result = self.run_release("0.2.1", *args)
            self.assertEqual(result.returncode, 64, args)
            self.assertIn("release.sh", result.stderr)

    def test_unknown_flag_is_refused(self):
        result = self.run_release("0.2.1", "--sign")
        self.assertEqual(result.returncode, 64)


class ReleaseUnsignedPackageTests(unittest.TestCase):
    """A local unsigned package must not touch the signed release folders
    release.sh writes under App/build/release/<version>/. Runs in a
    throwaway repository with a fake bundle.sh and codesign."""

    FAKE_BUNDLE = """#!/bin/bash
set -eu
app_dir="$(cd "$(dirname "$0")/.." && pwd)"
mkdir -p "$app_dir/build/Mference.app/Contents/MacOS"
printf '#!/bin/sh\\nexit 0\\n' > "$app_dir/build/Mference.app/Contents/MacOS/Mference"
chmod 755 "$app_dir/build/Mference.app/Contents/MacOS/Mference"
cp "$app_dir/Resources/Info.plist" "$app_dir/build/Mference.app/Contents/Info.plist"
"""

    def test_signed_release_output_survives_an_unsigned_package(self):
        tmp = pathlib.Path(tempfile.mkdtemp(prefix="mference-unsigned-test."))
        self.addCleanup(shutil.rmtree, tmp, ignore_errors=True)
        root = tmp / "repo"
        scripts = root / "App" / "Scripts"
        scripts.mkdir(parents=True)
        shutil.copy(RELEASE, scripts / "release_unsigned.sh")
        (scripts / "bundle.sh").write_text(self.FAKE_BUNDLE)
        (scripts / "bundle.sh").chmod(0o755)
        (root / "App" / "Resources").mkdir()
        make_app(tmp / "plist-src", "0.2.1")
        shutil.copy(tmp / "plist-src" / "Mference.app" / "Contents" / "Info.plist",
                    root / "App" / "Resources" / "Info.plist")
        (root / ".gitignore").write_text("App/build/\n")
        env = {k: v for k, v in os.environ.items() if not k.startswith("GIT_")}
        git = ["git", "-C", str(root), "-c", "user.name=test", "-c", "user.email=test@example.invalid",
               "-c", "commit.gpgsign=false"]
        subprocess.run(["git", "init", "-q", str(root)], check=True, env=env)
        subprocess.run([*git, "add", "-A"], check=True, env=env)
        subprocess.run([*git, "commit", "-q", "-m", "fixture"], check=True, env=env)
        signed = root / "App" / "build" / "release" / "0.2.1"
        signed.mkdir(parents=True)
        (signed / "RELEASE.txt").write_text("app_notarization=keep-me\n")
        bin_dir = tmp / "bin"
        bin_dir.mkdir()
        (bin_dir / "codesign").write_text("#!/bin/bash\nif [[ \"$1\" == --verify ]]; then exit 0; fi\necho Signature=adhoc >&2\n")
        (bin_dir / "codesign").chmod(0o755)
        result = subprocess.run(["/bin/bash", str(scripts / "release_unsigned.sh"), "0.2.1"],
                                env=dict(env, PATH=f"{bin_dir}:{os.environ['PATH']}"),
                                capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual((signed / "RELEASE.txt").read_text(), "app_notarization=keep-me\n")
        self.assertTrue((root / "App" / "build" / "release-unsigned" / "Mference.dmg").exists())


PUBLISH = REPO / "App" / "Scripts" / "publish_release_assets.sh"

# A stand-in for the GitHub CLI. It logs each call as one JSON line and
# answers from state.json: "release" (absent = no release) with isDraft,
# isPrerelease, targetCommitish and assets; "view_error", a failure of
# `release view` other than a missing release; and "commits", the SHAs GitHub
# knows, by tag name or SHA. Like GitHub, a draft has no tag in "commits".
# "api_error" makes a lookup fail for another reason than an unknown ref, and
# "fail" lists release verbs (upload, edit) that fail after the checks.
FAKE_GH = """#!/usr/bin/env python3
import json, os, sys
state_dir = os.environ["FAKE_GH_STATE"]
args = sys.argv[1:]
with open(os.path.join(state_dir, "calls.jsonl"), "a") as log:
    log.write(json.dumps(args) + "\\n")
state = json.load(open(os.path.join(state_dir, "state.json")))
def jq(value, args):
    if "--jq" in args:
        key = args[args.index("--jq") + 1].lstrip(".")
        if key == "assets[].name":
            for asset in value.get("assets", []):
                print(asset["name"])
            return
        value = value[key]
    print(json.dumps(value) if not isinstance(value, str) else value)
if args[:2] == ["release", "view"]:
    if "assets_view_error" in state and "assets" in args:
        print(state["assets_view_error"], file=sys.stderr); sys.exit(1)
    if "view_error" in state:
        print(state["view_error"], file=sys.stderr); sys.exit(1)
    if "release" not in state:
        print("release not found", file=sys.stderr); sys.exit(1)
    release = {"targetCommitish": "main", "assets": [], **state["release"]}
    jq(release, args); sys.exit(0)
if args[0] == "api" and args[1].startswith("repos/"):
    ref = args[1].rsplit("/", 1)[1]
    if ref in state.get("api_error", {}):
        print(state["api_error"][ref], file=sys.stderr); sys.exit(1)
    if ref not in state.get("commits", {}):
        print(f"gh: No commit found for SHA: {ref} (HTTP 422)", file=sys.stderr); sys.exit(1)
    jq({"sha": state["commits"][ref]}, args); sys.exit(0)
if args[:2] in (["release", "create"], ["release", "upload"], ["release", "edit"]):
    if args[1] in state.get("fail", []):
        print(f"gh: release {args[1]} failed: connection reset", file=sys.stderr); sys.exit(1)
    sys.exit(0)
print("fake gh: unexpected call " + " ".join(args), file=sys.stderr)
sys.exit(2)
"""

HEAD = "a" * 40
OTHER = "b" * 40


class PublishReleaseAssetsTests(unittest.TestCase):
    def setUp(self):
        self.tmp = pathlib.Path(tempfile.mkdtemp(prefix="mference-publish-test."))
        self.addCleanup(shutil.rmtree, self.tmp, ignore_errors=True)
        bin_dir = self.tmp / "bin"
        bin_dir.mkdir()
        gh = bin_dir / "gh"
        gh.write_text(FAKE_GH)
        gh.chmod(0o755)
        self.path = f"{bin_dir}:{os.environ['PATH']}"
        self.assets = self.tmp / "release"
        self.assets.mkdir()
        (self.assets / "Mference.dmg").write_bytes(b"dmg")
        (self.assets / "Mference.dmg.sha256").write_text("0" * 64 + "  Mference.dmg\n")
        (self.assets / "RELEASE_NOTES.md").write_text("notes\n")

    def run_publish(self, state: dict) -> tuple:
        (self.tmp / "state.json").write_text(json.dumps(state))
        env = dict(os.environ, PATH=self.path, FAKE_GH_STATE=str(self.tmp))
        result = subprocess.run(["/bin/bash", str(PUBLISH), "0.2.1", HEAD, str(self.assets)],
                                env=env, capture_output=True, text=True)
        log = self.tmp / "calls.jsonl"
        calls = [json.loads(line) for line in log.read_text().splitlines()] if log.exists() else []
        return result, calls

    @staticmethod
    def find(calls: list, *prefix: str) -> list:
        return [c for c in calls if c[:len(prefix)] == list(prefix)]

    def assert_nothing_changed(self, calls: list) -> None:
        for verb in ("create", "upload", "edit"):
            self.assertEqual(self.find(calls, "release", verb), [], verb)

    def test_published_release_on_another_commit_is_refused_before_upload(self):
        result, calls = self.run_publish({
            "release": {"isDraft": False, "isPrerelease": True},
            "commits": {"v0.2.1": OTHER, HEAD: HEAD},
        })
        self.assertNotEqual(result.returncode, 0)
        self.assertIn(OTHER[:12], result.stderr)
        self.assertNotIn(OTHER, result.stderr)
        self.assert_nothing_changed(calls)

    def test_published_prerelease_on_the_built_commit_gets_new_files_and_a_warning(self):
        result, calls = self.run_publish({
            "release": {"isDraft": False, "isPrerelease": True},
            "commits": {"v0.2.1": HEAD, HEAD: HEAD},
        })
        self.assertEqual(result.returncode, 0, result.stderr)
        upload = self.find(calls, "release", "upload", "v0.2.1")
        self.assertEqual(len(upload), 1)
        self.assertIn("--clobber", upload[0])
        self.assertTrue(any(a.endswith("/Mference.dmg") for a in upload[0]))
        self.assertTrue(any(a.endswith("/Mference.dmg.sha256") for a in upload[0]))
        edit = self.find(calls, "release", "edit", "v0.2.1")
        self.assertEqual(len(edit), 1)
        self.assertIn(str(self.assets / "RELEASE_NOTES.md"), edit[0])
        self.assertNotIn("--prerelease=false", edit[0])
        out = result.stdout + result.stderr
        self.assertIn("pre-release", out)
        self.assertIn("releases/latest", out)
        self.assertEqual(self.find(calls, "release", "create"), [])

    def test_sparkle_zip_is_uploaded_with_the_dmg_and_not_reported_stale(self):
        (self.assets / "Mference-0.2.1.zip").write_bytes(b"zip")
        result, calls = self.run_publish({
            "release": {"isDraft": True, "isPrerelease": False,
                        "assets": [{"name": "Mference.dmg"}, {"name": "Mference.dmg.sha256"},
                                   {"name": "Mference-0.2.1.zip"}]},
            "commits": {HEAD: HEAD},
        })
        self.assertEqual(result.returncode, 0, result.stderr)
        upload = self.find(calls, "release", "upload", "v0.2.1")
        self.assertEqual(len(upload), 1)
        self.assertIn(str(self.assets / "Mference-0.2.1.zip"), upload[0])
        self.assertNotIn("also has", result.stdout + result.stderr)

    def test_a_published_sparkle_zip_is_never_replaced(self):
        # The live appcast signs the zip already published; new bytes under
        # the same name would fail every installed copy's update.
        (self.assets / "Mference-0.2.1.zip").write_bytes(b"a rebuilt zip")
        result, calls = self.run_publish({
            "release": {"isDraft": False, "isPrerelease": False,
                        "assets": [{"name": "Mference.dmg"}, {"name": "Mference.dmg.sha256"},
                                   {"name": "Mference-0.2.1.zip"}]},
            "commits": {"v0.2.1": HEAD, HEAD: HEAD},
        })
        self.assertEqual(result.returncode, 0, result.stderr)
        upload = self.find(calls, "release", "upload", "v0.2.1")
        self.assertEqual(len(upload), 1)
        self.assertTrue(any(a.endswith("/Mference.dmg") for a in upload[0]))
        self.assertFalse(any(a.endswith(".zip") for a in upload[0]), upload[0])
        self.assertIn("kept the published Mference-0.2.1.zip", result.stdout + result.stderr)

    def test_a_failed_zip_lookup_on_a_published_release_uploads_nothing(self):
        # Fails closed: a rate limit must never let the signed zip be replaced.
        (self.assets / "Mference-0.2.1.zip").write_bytes(b"a rebuilt zip")
        result, calls = self.run_publish({
            "release": {"isDraft": False, "isPrerelease": False},
            "commits": {"v0.2.1": HEAD, HEAD: HEAD},
            "assets_view_error": "HTTP 403: API rate limit exceeded",
        })
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("could not list", result.stderr)
        self.assert_nothing_changed(calls)

    def test_an_old_sparkle_zip_is_reported_when_none_is_uploaded(self):
        # A DMG rebuilt without its zip leaves the old build's zip attached.
        result, _ = self.run_publish({
            "release": {"isDraft": False, "isPrerelease": False,
                        "assets": [{"name": "Mference.dmg"}, {"name": "Mference.dmg.sha256"},
                                   {"name": "Mference-0.2.1.zip"}]},
            "commits": {"v0.2.1": HEAD, HEAD: HEAD},
        })
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("also has Mference-0.2.1.zip attached", result.stdout + result.stderr)

    def test_without_a_sparkle_zip_only_the_dmg_is_uploaded(self):
        result, calls = self.run_publish({"commits": {HEAD: HEAD}})
        self.assertEqual(result.returncode, 0, result.stderr)
        upload = self.find(calls, "release", "upload", "v0.2.1")
        self.assertEqual(len(upload), 1)
        self.assertFalse(any(a.endswith(".zip") for a in upload[0]), upload[0])

    def test_published_release_on_the_built_commit_has_no_warning(self):
        result, calls = self.run_publish({
            "release": {"isDraft": False, "isPrerelease": False,
                        "assets": [{"name": "Mference.dmg"}, {"name": "Mference.dmg.sha256"}]},
            "commits": {"v0.2.1": HEAD, HEAD: HEAD},
        })
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertNotIn("WARNING", result.stdout + result.stderr)
        self.assertEqual(len(self.find(calls, "release", "upload", "v0.2.1")), 1)

    def test_other_assets_on_the_release_are_reported(self):
        result, _ = self.run_publish({
            "release": {"isDraft": False, "isPrerelease": False,
                        "assets": [{"name": "Mference.dmg"}, {"name": "Mference.zip"}]},
            "commits": {"v0.2.1": HEAD, HEAD: HEAD},
        })
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("Mference.zip", result.stdout + result.stderr)

    def test_draft_is_moved_to_the_built_commit_and_stays_a_draft(self):
        # GitHub makes no tag for a draft, so "commits" has none.
        result, calls = self.run_publish({
            "release": {"isDraft": True, "isPrerelease": False, "targetCommitish": OTHER},
            "commits": {HEAD: HEAD},
        })
        self.assertEqual(result.returncode, 0, result.stderr)
        out = result.stdout + result.stderr
        self.assertIn("draft", out)
        self.assertNotIn("unknown", out)
        retarget = [c for c in self.find(calls, "release", "edit", "v0.2.1") if "--target" in c]
        self.assertEqual(len(retarget), 1)
        self.assertEqual(retarget[0][retarget[0].index("--target") + 1], HEAD)
        # The target moves before the new files go up, so they are never
        # attached to a draft on another commit.
        upload = self.find(calls, "release", "upload", "v0.2.1")
        self.assertEqual(len(upload), 1)
        self.assertLess(calls.index(retarget[0]), calls.index(upload[0]))
        for call in calls:
            self.assertNotIn("--draft=false", call)

    def test_draft_that_cannot_be_moved_gets_no_files(self):
        result, calls = self.run_publish({
            "release": {"isDraft": True, "isPrerelease": False, "targetCommitish": OTHER},
            "commits": {HEAD: HEAD},
            "fail": ["edit"],
        })
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("nothing was uploaded", result.stderr)
        self.assertEqual(self.find(calls, "release", "upload"), [])

    def test_draft_needs_the_commit_on_github(self):
        result, calls = self.run_publish({
            "release": {"isDraft": True, "isPrerelease": False, "targetCommitish": OTHER},
            "commits": {},
        })
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("push", result.stderr)
        self.assert_nothing_changed(calls)

    def test_unreadable_release_is_not_taken_for_a_missing_one(self):
        result, calls = self.run_publish({"view_error": "HTTP 401: Bad credentials", "commits": {HEAD: HEAD}})
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("401", result.stderr)
        self.assert_nothing_changed(calls)

    def test_failed_upload_says_what_state_the_release_is_in(self):
        result, _ = self.run_publish({
            "release": {"isDraft": False, "isPrerelease": False},
            "commits": {"v0.2.1": HEAD, HEAD: HEAD},
            "fail": ["upload"],
        })
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("may have no Mference.dmg", result.stderr)
        self.assertIn("run it again", result.stderr)

    def test_failed_upload_to_a_moved_draft_says_it_was_moved(self):
        result, calls = self.run_publish({
            "release": {"isDraft": True, "isPrerelease": False, "targetCommitish": OTHER},
            "commits": {HEAD: HEAD},
            "fail": ["upload"],
        })
        self.assertNotEqual(result.returncode, 0)
        self.assertTrue([c for c in self.find(calls, "release", "edit") if "--target" in c])
        self.assertIn(f"now targets {HEAD[:12]}", result.stderr)
        self.assertIn("run it again", result.stderr)

    def test_failed_notes_edit_says_the_notes_are_stale(self):
        result, _ = self.run_publish({
            "release": {"isDraft": False, "isPrerelease": False},
            "commits": {"v0.2.1": HEAD, HEAD: HEAD},
            "fail": ["edit"],
        })
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("notes still describe the old files", result.stderr)

    def test_failed_tag_lookup_is_not_taken_for_a_missing_tag(self):
        result, calls = self.run_publish({
            "commits": {HEAD: HEAD},
            "api_error": {"v0.2.1": "gh: API rate limit exceeded (HTTP 403)"},
        })
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("HTTP 403", result.stderr)
        self.assert_nothing_changed(calls)

    def test_new_release_refuses_a_tag_already_on_another_commit(self):
        result, calls = self.run_publish({"commits": {"v0.2.1": OTHER, HEAD: HEAD}})
        self.assertNotEqual(result.returncode, 0)
        self.assertIn(OTHER[:12], result.stderr)
        self.assert_nothing_changed(calls)

    def test_new_release_needs_the_commit_on_github(self):
        result, calls = self.run_publish({"commits": {}})
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("push", result.stderr)
        self.assertEqual(self.find(calls, "release", "create"), [])
        self.assertEqual(self.find(calls, "release", "upload"), [])

    def test_new_release_is_a_draft_on_the_built_commit(self):
        result, calls = self.run_publish({"commits": {HEAD: HEAD}})
        self.assertEqual(result.returncode, 0, result.stderr)
        create = self.find(calls, "release", "create", "v0.2.1")
        self.assertEqual(len(create), 1)
        self.assertIn("--draft", create[0])
        self.assertNotIn("--prerelease", create[0])
        self.assertEqual(create[0][create[0].index("--target") + 1], HEAD)
        self.assertEqual(len(self.find(calls, "release", "upload", "v0.2.1")), 1)

    def test_new_release_title_is_plain_unless_the_folder_names_one(self):
        result, calls = self.run_publish({"commits": {HEAD: HEAD}})
        self.assertEqual(result.returncode, 0, result.stderr)
        create = self.find(calls, "release", "create", "v0.2.1")[0]
        self.assertEqual(create[create.index("--title") + 1], "Mference 0.2.1")

    def test_title_from_the_folder_is_set_on_a_new_and_an_existing_release(self):
        (self.assets / "RELEASE_TITLE").write_text("Mference 0.2.1 (unsigned preview)\n")
        result, calls = self.run_publish({"commits": {HEAD: HEAD}})
        self.assertEqual(result.returncode, 0, result.stderr)
        create = self.find(calls, "release", "create", "v0.2.1")[0]
        self.assertEqual(create[create.index("--title") + 1], "Mference 0.2.1 (unsigned preview)")
        (self.tmp / "calls.jsonl").unlink()
        result, calls = self.run_publish({"release": {"isDraft": False, "isPrerelease": False,
                                                      "targetCommitish": "main", "assets": []},
                                          "commits": {"v0.2.1": HEAD, HEAD: HEAD}})
        self.assertEqual(result.returncode, 0, result.stderr)
        titled = [c for c in self.find(calls, "release", "edit", "v0.2.1") if "--title" in c]
        self.assertEqual(len(titled), 1, calls)
        self.assertEqual(titled[0][titled[0].index("--title") + 1], "Mference 0.2.1 (unsigned preview)")


if __name__ == "__main__":
    unittest.main()
