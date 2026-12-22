"""Offline DMG builder tests. Synthetic data only, no network, GUI or real identities."""

import hashlib
from contextlib import ExitStack
import json
import os
from pathlib import Path
import plistlib
import shutil
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

SCRIPTS = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SCRIPTS))
import offline_installer as builder  # noqa: E402


def pin(name, data):
    return {"fileName": name, "sizeBytes": len(data), "sha256": hashlib.sha256(data).hexdigest()}


class InstallerScriptTests(unittest.TestCase):
    def test_create_image_uses_supported_folder_creator_with_matching_format(self):
        image = self.directory / "installer image.dmg"
        title = "Install Mference 0.4"
        reply = subprocess.CompletedProcess([], 0, stdout="from --volumeName <name> --format ULFO")
        with mock.patch.object(builder.subprocess, "run", return_value=reply) as query, \
             mock.patch.object(builder, "run") as create:
            builder.create_image(self.payload, image, title)
        self.assertEqual(query.call_args.args[0], ["/usr/sbin/diskutil", "image", "create", "from", "--help"])
        create.assert_called_once_with("/usr/sbin/diskutil", "image", "create", "from", "--format", "ULFO",
                                       "--volumeName", title, self.payload, image)

    def test_create_image_uses_legacy_command_only_for_unsupported_tools(self):
        image = self.directory / "old.dmg"
        for code, output in [(1, "unsupported"), (0, "usage: diskutil image"), (0, "--volumeName --format UDZO")]:
            reply = subprocess.CompletedProcess([], code, stdout=output)
            with self.subTest(output=output), mock.patch.object(builder.subprocess, "run", return_value=reply), \
                 mock.patch.object(builder, "run") as create:
                builder.create_image(self.payload, image, "Install Mference")
                create.assert_called_once_with("/usr/bin/hdiutil", "create", "-volname", "Install Mference",
                                               "-srcfolder", self.payload, "-fs", "APFS", "-format", "ULFO", image)

    def test_create_image_does_not_retry_an_incomplete_write(self):
        reply = subprocess.CompletedProcess([], 0, stdout="--volumeName --format ULFO")
        failure = subprocess.CalledProcessError(1, "diskutil")
        with mock.patch.object(builder.subprocess, "run", return_value=reply), \
             mock.patch.object(builder, "run", side_effect=failure) as create, \
             self.assertRaises(subprocess.CalledProcessError):
            builder.create_image(self.payload, self.directory / "failed.dmg", "Install Mference")
        self.assertEqual(create.call_count, 1)

    def test_verify_image_never_mounts_after_failed_checksum(self):
        image = self.directory / "failed.dmg"
        with mock.patch.object(builder, "run", side_effect=subprocess.CalledProcessError(1, "verify")) as run, \
             self.assertRaises(subprocess.CalledProcessError):
            builder.verify_image(image, False, {})
        run.assert_called_once_with("/usr/bin/hdiutil", "verify", image)

    def setUp(self):
        self.workspace = tempfile.TemporaryDirectory(prefix="offline setup test ")
        self.addCleanup(self.workspace.cleanup)
        self.directory = Path(self.workspace.name)
        self.models = self.directory / "existing files"
        self.models.mkdir()
        self.pins = {}
        for role, name in [("model", "test.gguf"), ("vision", "test-mmproj.gguf")]:
            data = b"GGUF" + name.encode()
            (self.models / name).write_bytes(data)
            self.pins[role] = pin(name, data)
        self.app = self.directory / "Mference.app"
        self.plist = {"CFBundleIdentifier": "ai.mference.app.dev",
                      "CFBundleVersion": "12", "CFBundleShortVersionString": "0.4.0",
                      "CFBundlePackageType": "APPL", "CFBundleExecutable": "Mference"}
        self.payload = self.directory / "helper"
        self.payload.mkdir()

    def test_mode_and_model_folder_are_explicit(self):
        for args in ([], ["build"], ["build", "--model-dir", str(self.models)],
                     ["notarize-app", "/tmp/arbitrary.app"], ["notarize-app", "--model-dir", str(self.models)],
                     ["build", "--development", "--notarize", "--model-dir", str(self.models)],
                     ["build", "--development", "--developer-id", "--model-dir", str(self.models)]):
            with self.subTest(args=args):
                result = subprocess.run([sys.executable, "-B", str(SCRIPTS / "offline_installer.py"), *args],
                                        capture_output=True, text=True, timeout=15)
                self.assertNotEqual(result.returncode, 0)
                self.assertNotIn("Traceback", result.stderr)
        self.assertEqual(sorted(p.name for p in self.directory.iterdir()), ["existing files", "helper"])

    def test_ad_hoc_release_and_team_confusion_are_refused(self):
        team = "WJG99LR2KK"
        accepted = '  1) ' + "B" * 40 + ' "Developer ID Application: Account (' + team + ')"'
        wrong = '  2) ' + "C" * 40 + ' "Developer ID Application: Other (OTHERMAC01)"'
        installer = '  3) ' + "D" * 40 + ' "Developer ID Installer: Account (' + team + ')"'
        lines = "\n".join([wrong, installer, accepted])
        self.assertEqual(builder.identity(lines), "B" * 40)
        self.assertEqual(builder.identity(lines, "b" * 40), "B" * 40)
        for requested in ("C" * 40, "D" * 40, "-", "Account", "Developer ID Application"):
            with self.assertRaises(builder.BuildError):
                builder.identity(lines, requested)
        with self.assertRaises(builder.BuildError):
            builder.identity("\n".join([wrong, installer]))

    def test_existing_files_are_verified_without_modification(self):
        builder.verify_models(self.models, self.pins)
        for role, record in self.pins.items():
            with self.subTest(role=role):
                source = self.models / record["fileName"]
                original = source.read_bytes()
                for data in (b"x", b"x" * len(original)):
                    source.write_bytes(data)
                    with self.assertRaises(builder.BuildError):
                        builder.verify_models(self.models, self.pins)
                    self.assertEqual(source.read_bytes(), data)
                source.write_bytes(original)
                source.rename(self.directory / role)
                source.symlink_to(self.directory / role)
                with self.assertRaises(builder.BuildError):
                    builder.verify_models(self.models, self.pins)
                source.unlink()
                (self.directory / role).rename(source)
        self.assertEqual(list(self.payload.iterdir()), [])

    @unittest.skipUnless(sys.platform == "darwin", "Uses ad hoc signatures")
    def test_bad_bundle_identity_or_mismatched_pins_are_refused_before_packaging(self):
        for wrong in (dict(CFBundleIdentifier="ai.mference.app"),
                      dict(SUFeedURL="https://example.invalid/feed"),
                      dict(CFBundleVersion="bogus")):
            with self.subTest(wrong=wrong), self.assertRaises(builder.BuildError):
                builder.validate_info({**self.plist, **wrong}, release=False)
        with self.assertRaises(builder.BuildError):
            builder.validate_info(self.plist, release=True)
        self.assertEqual(builder.validate_info(self.plist, release=False), ("0.4.0", 12))
        self.make_app()
        bogus = {**self.pins, "vision": pin("old.gguf", b"old")}
        with self.assertRaises(builder.BuildError):
            builder.verify_app(self.app, release=False, pins=bogus)

    def test_refuses_an_existing_output_and_leaves_other_downloads_intact(self):
        sentinel = self.directory / "prior build"
        sentinel.write_text("preserve this")
        with self.assertRaises(builder.BuildError):
            builder.build(self.models, self.directory, release=False)
        self.assertEqual(sentinel.read_text(), "preserve this")

    def test_installer_identity_and_build_track_the_embedded_application(self):
        source = plistlib.loads((builder.APP / "Resources/Info.plist").read_bytes())
        version, build = builder.validate_info(source, release=True)
        manifest = {"version": version, "build": build}
        for release, bundle in [(True, builder.APP_ID), (False, builder.DEV_ID)]:
            info = dict(CFBundleIdentifier=bundle + ".installer", CFBundlePackageType="APPL",
                        CFBundleExecutable="MferenceInstaller", CFBundleVersion=str(build),
                        CFBundleShortVersionString=version, LSMinimumSystemVersion="26.0")
            builder.validate_helper(info, manifest, release)
            for changed in (dict(CFBundleIdentifier=bundle), dict(CFBundleExecutable="Mference"),
                            dict(CFBundleVersion=str(build + 1)), dict(CFBundleShortVersionString="1.0.0-test"),
                            dict(LSMinimumSystemVersion="11.0")):
                with self.subTest(changed=changed), self.assertRaises(builder.BuildError):
                    builder.validate_helper({**info, **changed}, manifest, release)

    def make_app(self):
        contents = self.app / "Contents"
        resources = contents / "Resources"
        (resources / "Licenses").mkdir(parents=True)
        (resources / "Licenses" / "Gemma.txt").write_text("Example")
        (resources / "Licenses" / "LICENSE-APACHE").write_text("Fixture")
        (resources / "Gemma.json").write_text(json.dumps(self.pins))
        (contents / "Info.plist").write_bytes(plistlib.dumps(self.plist))
        (contents / "MacOS").mkdir()
        shutil.copy("/usr/bin/true", contents / "MacOS" / "Mference")
        subprocess.run(["/usr/bin/codesign", "--force", "--sign", "-", "--timestamp=none", self.app], check=True)

    @unittest.skipUnless(sys.platform == "darwin", "Uses ditto and ad hoc signatures")
    def test_relocated_payload_round_trips_both_pins_the_app_and_terms(self):
        self.make_app()
        version, number = builder.verify_app(self.app, release=False, pins=self.pins)
        manifest = builder.package_payload(self.payload, self.app, self.models, self.pins, version, number)
        moved = self.directory / "moved folder"
        self.payload.rename(moved)
        self.assertEqual(json.loads((moved / "Offline.json").read_bytes()), manifest)
        self.assertEqual(manifest["build"], 12)
        self.assertEqual(manifest["version"], "0.4.0")
        builder.verify_models(moved, self.pins)
        for key in ["model", "vision"]:
            self.assertEqual(manifest[key], self.pins[key])
        self.assertEqual((moved / "Licenses/Gemma.txt").read_text(), "Example")
        self.assertEqual((moved / "Licenses/LICENSE-APACHE").read_text(), "Fixture")
        archive = moved / "Mference.zip"
        self.assertEqual(archive.stat().st_size, manifest["archiveBytes"])
        self.assertEqual(builder.digest(archive), manifest["archiveSHA256"])
        target = self.directory / "isolated"
        subprocess.run(["/usr/bin/ditto", "-x", "-k", archive, target], check=True)
        builder.verify_app(target / "Mference.app", release=False, pins=self.pins)
        self.assertFalse(list((target / "Mference.app").rglob("*.gguf")))

    @unittest.skipUnless(sys.platform == "darwin", "Uses ditto and ad hoc signatures")
    def test_tampering_after_input_verification_fails_readback(self):
        self.make_app()
        copy = shutil.copyfile

        def corrupt(source, destination, **kwargs):
            copied = copy(source, destination, **kwargs)
            if str(source).endswith("test-mmproj.gguf"):
                Path(copied).write_bytes(b"X" * self.pins["vision"]["sizeBytes"])
            return copied

        with mock.patch.object(builder.shutil, "copyfile", side_effect=corrupt):
            with self.assertRaises(builder.BuildError):
                builder.package_payload(self.payload, self.app, self.models, self.pins, "0.4.0", 12)

    def test_finalize_refuses_development_and_changed_candidates_before_submission(self):
        output = self.directory / "new"
        dmg = self.directory / "Mference-offline-candidate.dmg"
        dmg.write_bytes(b"candidate")
        receipt = self.directory / "INSTALLER.json"
        with mock.patch.object(builder, "notarize") as submit:
            for channel, digest in [("development", builder.digest(dmg)), ("candidate", "x" * 64)]:
                receipt.write_text(json.dumps({"channel": channel, "sha256": digest, "image": dmg.name}))
                with self.subTest(channel=channel), self.assertRaises(builder.BuildError):
                    builder.finalize(dmg, output)
                self.assertFalse(output.exists())
            submit.assert_not_called()

    def test_apples_response_controls_stapling_and_gatekeeper(self):
        image = self.directory / "signed candidate.dmg"
        with mock.patch.object(builder, "run") as command:
            command.return_value = '{"id":"1234","status":"Invalid"}'
            with self.assertRaises(builder.BuildError):
                builder.notarize(image)
            self.assertEqual(command.call_count, 1)
            self.assertIn("--keychain-profile", command.call_args.args)
            self.assertIn("--wait", command.call_args.args)
            self.assertNotIn("--password", command.call_args.args)
            command.reset_mock()
            command.return_value = '{"id":"abcd","status":"Accepted"}'
            self.assertEqual(builder.notarize(image), "abcd")
            calls = [call.args for call in command.call_args_list]
            self.assertTrue(any("staple" in args for args in calls))
            self.assertTrue(any("validate" in args for args in calls))
            self.assertTrue(any("context:primary-signature" in args for args in calls))

    def prepare_app_submission(self):
        self.plist = plistlib.loads((builder.APP / "Resources/Info.plist").read_bytes())
        (self.directory / "Resources").mkdir()
        (self.directory / "Resources/Info.plist").write_bytes(plistlib.dumps(self.plist))
        self.app = self.directory / "build/Mference.app"
        self.make_app()
        self.clean = dict(commit="a" * 40, dirty=False)
        self.actions = []
        self.response = {"id": "test-submission-01", "status": "Accepted"}
        original = builder.run

        def mock_run(*args):
            self.actions.append(args)
            if args[0] == "/usr/bin/ditto":
                return original(*args)
            if args[:3] == ("/usr/bin/xcrun", "notarytool", "submit"):
                self.assertEqual(args[3].name, "Mference.zip")
                self.assertEqual(args[4:], ("--keychain-profile", "test-notary", "--wait", "--output-format", "json"))
                return json.dumps(self.response)
            if args[:2] == ("/usr/bin/xcrun", "stapler") or args[0] == "/usr/sbin/spctl":
                self.assertEqual(args[-1], self.app)
                return ""
            raise AssertionError(f"Unexpected command {args}")

        stack = ExitStack()
        self.addCleanup(stack.close)
        stack.enter_context(mock.patch.dict(os.environ, MFERENCE_NOTARY_PROFILE="test-notary"))
        stack.enter_context(mock.patch.object(builder, "APP", self.directory))
        stack.enter_context(mock.patch.object(builder, "engine_pins", return_value=self.pins))
        stack.enter_context(mock.patch.object(builder, "run", side_effect=mock_run))
        self.revision = stack.enter_context(mock.patch.object(builder, "revision", return_value=self.clean))
        self.verify = stack.enter_context(mock.patch.object(builder, "verify_signature"))

    @unittest.skipUnless(sys.platform == "darwin", "Uses ditto and an ad hoc fixture")
    def test_build_path_in_resources_or_code_stops_submission(self):
        self.prepare_app_submission()
        private = self.directory / "build temp"
        for prefix, name in [(builder.ROOT, "kernel.metallib"), (Path.home(), "module.pyc"),
                             (private, "direct_url.json")]:
            with self.subTest(name=name):
                path = self.app / "Contents/Resources" / name
                path.write_bytes(b"\x00\xff" + os.fsencode(prefix / "build" / "source.cpp") + b"\x00")
                with mock.patch.object(tempfile, "gettempdir", return_value=str(private)), \
                     self.assertRaisesRegex(builder.BuildError, "build path"):
                    builder.notarize_app()
                self.assertFalse(self.actions)
                path.unlink()

    def test_rejects_escaped_checkout_and_external_link(self):
        path = self.payload / "wheel.json"
        nested = self.directory / "checkout with spaces"
        path.write_text((nested / "cache" / "wheel").as_uri())
        with mock.patch.object(builder, "ROOT", nested), self.assertRaisesRegex(builder.BuildError, "build path"):
            builder.check_build_paths(self.payload)
        path.unlink()
        path.symlink_to(self.models)
        with self.assertRaisesRegex(builder.BuildError, "outside"):
            builder.check_build_paths(self.payload)

    def test_missing_or_redirected_product_cannot_pass_a_path_check(self):
        path = self.directory / "redirect"
        with self.assertRaises(builder.BuildError):
            builder.check_build_paths(path)
        path.symlink_to(self.payload, target_is_directory=True)
        with self.assertRaises(builder.BuildError):
            builder.check_build_paths(path)

    def test_allows_relocatable_paths_and_internal_links(self):
        module = self.payload / "module.pyc"
        module.write_bytes(b"\x00\xffMference/python/urllib/parse.py\x00")
        (self.payload / "module").symlink_to(module.name)
        builder.check_build_paths(self.payload)

    @unittest.skipUnless(sys.platform == "darwin", "Uses ditto and an ad hoc fixture")
    def test_notarize_app_only_submits_verified_app_and_records_acceptance(self):
        self.prepare_app_submission()
        record = builder.notarize_app()
        receipt = json.loads(record.read_bytes())
        self.assertEqual(receipt["submission"], self.response["id"])
        self.assertEqual(receipt["commit"], self.clean["commit"])
        self.assertEqual(receipt["version"], self.plist["CFBundleShortVersionString"])
        self.assertEqual(receipt["build"], int(self.plist["CFBundleVersion"]))
        self.assertEqual(len(receipt["archiveSHA256"]), 64)
        self.assertTrue(all(c.args[1:] == (True, builder.APP_ID) for c in self.verify.call_args_list))
        self.assertGreaterEqual(self.verify.call_count, 3)
        self.assertEqual([c[2] for c in self.actions if c[0] == "/usr/bin/xcrun"],
                         ["submit", "staple", "validate"])
        self.assertIn("execute", self.actions[-1])
        self.assertFalse(list(self.directory.rglob("*.zip")))
        self.assertFalse(list(self.directory.rglob("*.dmg")))

    @unittest.skipUnless(sys.platform == "darwin", "Uses ditto and an ad hoc fixture")
    def test_notarize_app_refuses_dirty_checkout_wrong_team_wrong_source_and_missing_pins(self):
        self.prepare_app_submission()
        self.revision.return_value = dict(self.clean, dirty=True)
        with self.assertRaises(builder.BuildError):
            builder.notarize_app()
        self.revision.return_value = self.clean
        self.verify.side_effect = builder.BuildError("wrong team")
        with self.assertRaises(builder.BuildError):
            builder.notarize_app()
        self.verify.side_effect = None
        info = self.app / "Contents/Info.plist"
        for key in ["CFBundleVersion", "CFBundleShortVersionString", "SUPublicEDKey"]:
            info.write_bytes(plistlib.dumps({**self.plist, key: "99.0.0" if "Short" in key else "123456"}))
            with self.subTest(key=key), self.assertRaises(builder.BuildError):
                builder.notarize_app()
        info.write_bytes(plistlib.dumps(self.plist))
        (self.app / "Contents/Resources/Gemma.json").write_text("{}")
        with self.assertRaises(builder.BuildError):
            builder.notarize_app()
        self.assertFalse(any("notarytool" in c or "stapler" in c for c in self.actions))

    @unittest.skipUnless(sys.platform == "darwin", "Uses ditto and an ad hoc fixture")
    def test_notarize_app_requires_acceptance_and_stable_source_before_stapling(self):
        self.prepare_app_submission()
        self.response["status"] = "Invalid"
        with self.assertRaisesRegex(builder.BuildError, "Invalid"):
            builder.notarize_app()
        self.response["status"] = "Accepted"
        self.revision.side_effect = [self.clean, self.clean, dict(self.clean, dirty=True)]
        with self.assertRaises(builder.BuildError):
            builder.notarize_app()
        self.assertFalse(any("stapler" in c or c[0] == "/usr/sbin/spctl" for c in self.actions))

    def test_signed_candidate_requires_this_revisions_notarized_executable(self):
        app = self.directory / "build/Mference.app"
        binary = app / "Contents/MacOS/Mference"
        binary.parent.mkdir(parents=True)
        binary.write_bytes(b"signed app")
        revision = dict(commit="a" * 40, dirty=False)
        record = dict(revision, submission="abc-123", version="0.4.0-beta.2", build=12,
                      executableSHA256=builder.digest(binary))
        receipt = app.parent / "APP-NOTARIZATION-abc-123.json"

        def lookup():
            return builder.app_proof(app, revision, record["version"], record["build"])

        with self.assertRaises(builder.BuildError):
            lookup()
        for change in [dict(commit="b" * 40), dict(dirty=True), dict(build=11), dict(version="0.4.0-beta.1"),
                       dict(executableSHA256="0" * 64), dict(submission="other")]:
            receipt.write_text(json.dumps(dict(record, **change)))
            with self.subTest(change=change), self.assertRaises(builder.BuildError):
                lookup()
        receipt.write_text(json.dumps(record))
        self.assertEqual(lookup(), dict(appSubmission="abc-123", executableSHA256=builder.digest(binary)))

    def test_finalize_reverifies_and_keeps_the_original_signed_candidate(self):
        output = self.directory / "new"
        original = b"fixture candidate"
        dmg = self.directory / "Mference-offline-candidate.dmg"
        dmg.write_bytes(original)
        revision = {"commit": "a" * 40, "dirty": False}
        receipt = dict(revision, channel="candidate", image=dmg.name, manifest=self.pins,
                       sha256=builder.digest(dmg), executableSHA256="b" * 64, appSubmission="abc-123")
        (self.directory / "INSTALLER.json").write_text(json.dumps(receipt))
        verified = []

        def verify(copy, release, pins):
            self.assertTrue(release)
            self.assertEqual(pins, self.pins)
            verified.append(copy.read_bytes())
            return receipt["executableSHA256"]

        def submit(copy):
            self.assertNotEqual(copy, dmg)
            self.assertEqual(verified, [original])
            copy.write_bytes(original + b"staple")
            return "fixture"

        with mock.patch.object(builder, "revision", return_value=revision), \
             mock.patch.object(builder, "engine_pins", return_value=self.pins), \
             mock.patch.object(builder, "verify_image", side_effect=verify), \
             mock.patch.object(builder, "notarize", side_effect=submit) as notarize, \
             mock.patch.object(builder, "deliver") as deliver:
            with mock.patch.object(builder, "verify_image", return_value="c" * 64), \
                 self.assertRaisesRegex(builder.BuildError, "executable"):
                builder.finalize(dmg, output)
            notarize.assert_not_called()
            builder.finalize(dmg, output)
        self.assertEqual(dmg.read_bytes(), original)
        self.assertEqual(verified, [original, original + b"staple"])
        self.assertEqual(deliver.call_args.args[2]["submission"], "fixture")
        self.assertEqual(deliver.call_args.args[2]["candidateSHA256"], builder.digest(dmg))

    @unittest.skipUnless(sys.platform == "darwin" and os.environ.get("MFERENCE_TEST_OFFLINE_DMG") == "1",
                         "Opt in to creating, mounting and detaching a temporary fixture disk image")
    def test_full_synthetic_dmg(self):
        resources = self.directory / "Resources"
        resources.mkdir()
        shutil.copyfile(builder.APP / "Resources/AppIcon.icns", resources / "AppIcon.icns")
        source = plistlib.loads((builder.APP / "Resources/Info.plist").read_bytes())
        self.plist.update(CFBundleVersion=source["CFBundleVersion"],
                          CFBundleShortVersionString=source["CFBundleShortVersionString"])
        self.make_app()
        (resources / "Info.plist").write_bytes(plistlib.dumps(source))
        build = self.directory / "build"
        build.mkdir()
        self.app.rename(build / "Mference.app")
        output = self.directory / "verified output"
        with mock.patch.object(builder, "APP", self.directory), \
             mock.patch.object(builder, "engine_pins", return_value=self.pins), \
             mock.patch.object(builder, "notarize") as submit:
            builder.build(self.models, output, release=False)
            submit.assert_not_called()
        receipt = json.loads((output / "INSTALLER.json").read_bytes())
        self.assertEqual(receipt["channel"], "development")
        self.assertEqual(receipt["manifest"]["version"], source["CFBundleShortVersionString"])
        self.assertEqual(receipt["manifest"]["build"], int(source["CFBundleVersion"]))
        self.assertEqual(receipt["manifest"]["model"], self.pins["model"])
        self.assertEqual(receipt["manifest"]["vision"], self.pins["vision"])
        self.assertEqual(receipt["sha256"], builder.digest(output / receipt["image"]))
        self.assertFalse(list(self.directory.glob(".mference-build-*")))
        env = dict(os.environ, MFERENCE_TEST_OFFLINE_IMAGE=str(output / receipt["image"]),
                   MFERENCE_TEST_OFFLINE_SYNTHETIC="1")
        result = subprocess.run(["Scripts/test.sh", "-j", "4", "--package-path", "App",
                                 "--disable-automatic-resolution", "--filter", "OfflineImageInstallTests"],
                                env=env, cwd=builder.ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                text=True)
        self.assertEqual(result.returncode, 0, result.stdout[-4000:])
        self.assertIn("MFERENCE_OFFLINE_8GIB_REFUSAL_OK", result.stdout, result.stdout[-2000:])
        self.assertIn("MFERENCE_OFFLINE_INSTALL_OK", result.stdout, result.stdout[-2000:])

        # A separate disposable install with a missing projector and a saved conversation.
        repair = subprocess.run(result.args, env=dict(env, MFERENCE_TEST_PARTIAL_REPAIR="1"),
                                cwd=builder.ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        self.assertEqual(repair.returncode, 0, repair.stdout[-4000:])
        self.assertIn("MFERENCE_PARTIAL_REPAIR_OK from build ", repair.stdout, repair.stdout[-2000:])
        self.assertNotIn("MFERENCE_OFFLINE_INSTALL_OK", repair.stdout)

    @unittest.skipUnless(sys.platform == "darwin", "Uses ad hoc signatures")
    def test_an_app_update_must_not_embed_gguf_weights_or_a_second_archive(self):
        self.make_app()
        for name in ["old.gguf", "Mference.zip"]:
            with self.subTest(name=name):
                extra = self.app / "Contents/Resources" / name
                extra.write_bytes(b"GGUF stale weights")
                subprocess.run(["/usr/bin/codesign", "--force", "--sign", "-", "--timestamp=none", self.app],
                               check=True)
                with self.assertRaises(builder.BuildError):
                    builder.verify_app(self.app, False, self.pins)
                extra.unlink()

    def test_candidate_requires_a_team_signature_and_never_submits(self):
        directory = self.directory / "candidate"
        version = builder.validate_info(plistlib.loads((builder.APP / "Resources/Info.plist").read_bytes()), True)
        lines = '  1) ' + "A" * 40 + ' "Developer ID Application: Test (WJG99LR2KK)"'
        with mock.patch.dict(os.environ, MFERENCE_SIGN_IDENTITY="A" * 40), \
             mock.patch.object(builder, "engine_pins", return_value=self.pins), \
             mock.patch.object(builder, "verify_app", return_value=version), \
             mock.patch.object(builder, "revision", return_value={"commit": "x", "dirty": False}), \
             mock.patch.object(builder, "size", return_value=64), \
             mock.patch.object(builder, "run", return_value=lines) as command, \
             mock.patch.object(builder, "make_image", return_value=self.pins) as package, \
             mock.patch.object(builder, "app_proof", return_value=dict(appSubmission="abc-123", executableSHA256="b" * 64)), \
             mock.patch.object(builder, "verify_image", return_value="b" * 64) as verify, \
             mock.patch.object(builder, "notarize") as submit, \
             mock.patch.object(builder, "deliver") as deliver:
            with mock.patch.object(builder, "verify_image", return_value="c" * 64), \
                 self.assertRaisesRegex(builder.BuildError, "executable"):
                builder.build(self.models, directory, release=True)
            deliver.assert_not_called()
            builder.build(self.models, directory, release=True)
        self.assertEqual(package.call_args.args[-1], "A" * 40)
        self.assertEqual(deliver.call_args.args[2]["channel"], "candidate")
        self.assertEqual(deliver.call_args.args[2]["appSubmission"], "abc-123")
        self.assertEqual(deliver.call_args.args[2]["executableSHA256"], "b" * 64)
        self.assertTrue(verify.call_args.args[1])
        self.assertTrue(all("notarytool" not in c.args for c in command.call_args_list))
        submit.assert_not_called()

    def test_staged_licenses_are_writable_even_if_the_checkout_is_read_only(self):
        checkout = self.directory / ".build/checkouts/Example"
        third_party = Path("ThirdPartyLicenses/audio/NOTICE")
        original = checkout / third_party
        original.parent.mkdir(parents=True)
        original.write_text("Audio credits")
        original.chmod(0o444)
        (checkout / "LICENSE").write_text("Example terms")
        (self.directory / "Package.resolved").write_text(json.dumps({"pins": [{"identity": "example"}]}))
        with mock.patch.object(builder, "APP", self.directory), mock.patch.object(builder, "engine_pins", return_value=self.pins):
            builder.prepare(self.payload)
        staged = self.payload / "Licenses/example" / third_party
        self.assertEqual(staged.read_bytes(), original.read_bytes())
        self.assertTrue(staged.stat().st_mode & 0o200)
        self.assertFalse(original.stat().st_mode & 0o200)

    def test_installer_uses_engine_pins_and_licenses_survive_ejection(self):
        self.assertIn("offline_installer.py", (SCRIPTS / "bundle.sh").read_text())
        self.assertTrue((SCRIPTS / "OfflineInstaller/Gemma.txt").is_file())
        source = (SCRIPTS / "offline_installer.py").read_text()
        self.assertIn("ProductWeights.gemmaR4", source)
        self.assertIn("ProductWeights.gemmaR4Vision", source)
        self.assertIn("ProductWeights.swift", source)
        self.assertIn("LICENSE-APACHE", source)
        self.assertIn("Package.resolved", source)
        self.assertNotIn("security find-generic-password", source)
        self.assertNotIn("https://api.github", source)


if __name__ == "__main__":
    unittest.main()
