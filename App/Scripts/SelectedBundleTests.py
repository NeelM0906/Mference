"""Disposable metadata only. Run with python3 -B App/Scripts/SelectedBundleTests.py."""
import contextlib
import io
import os
from pathlib import Path
import plistlib
import tempfile
import unittest
import zipfile

import SelectedBundle as bundle


def fixture():
    return {
        "CFBundlePackageType": "APPL", "CFBundleIdentifier": "ai.mference.app",
        "CFBundleName": "Mference", "CFBundleExecutable": "Mference",
        "CFBundleShortVersionString": "7.2.1-beta.4", "CFBundleVersion": "87",
        "LSMinimumSystemVersion": "26.0",
        "NSCalendarsFullAccessUsageDescription": "Show events.",
        "NSCalendarsUsageDescription": "Show events.",
        "NSServices": [{
            "NSMenuItem": {"default": "Ask Mference"}, "NSMessage": "askSelection",
            "NSPortName": "Mference", "NSSendTypes": ["public.file-url", "public.utf8-plain-text"],
        }],
    }


class SelectedBundleTests(unittest.TestCase):
    def setUp(self):
        root = tempfile.TemporaryDirectory()
        self.addCleanup(root.cleanup)
        self.app = Path(root.name).resolve() / "Synthetic product.app"
        self.info = self.app / "Contents/Info.plist"
        self.info.parent.mkdir(parents=True)

    def check(self, success):
        output = io.StringIO()
        with contextlib.redirect_stdout(output), contextlib.redirect_stderr(output):
            status = bundle.main([str(self.app), "--version", "7.2.1-beta.4", "--build", "87"])
        self.assertEqual(status, 0 if success else 1, output.getvalue())
        self.assertEqual("SELECTED_BUNDLE_METADATA_OK" in output.getvalue(), success)

    def test_xml_and_binary_are_read_only_and_type_order_is_irrelevant(self):
        info = fixture()
        for fmt in [plistlib.FMT_XML, plistlib.FMT_BINARY]:
            info["NSServices"][0]["NSSendTypes"].reverse()
            data = plistlib.dumps(info, fmt=fmt)
            self.info.write_bytes(data)
            self.check(True)
            self.assertEqual(self.info.read_bytes(), data)
            self.assertEqual(list(self.info.parent.iterdir()), [self.info])

    def test_rejects_wrong_product_version_and_calendar_declarations(self):
        for key, value in [
            ("CFBundleIdentifier", "ai.mference.app.dev"), ("CFBundleExecutable", "Other"),
            ("CFBundlePackageType", "BNDL"), ("LSMinimumSystemVersion", "25.0"),
            ("CFBundleShortVersionString", "7.2.1"), ("CFBundleVersion", "86"),
            ("CFBundleVersion", 87), ("NSCalendarsFullAccessUsageDescription", " "),
            ("NSCalendarsUsageDescription", False), ("NSServices", []), ("NSServices", "askSelection"),
        ]:
            with self.subTest(key=key, value=value):
                self.info.write_bytes(plistlib.dumps({**fixture(), key: value}))
                self.check(False)

    def test_rejects_ambiguous_or_writable_services(self):
        for change in [
            {"NSMenuItem": {"default": "Other"}}, {"NSMessage": "other"}, {"NSPortName": "Other"},
            {"NSReturnTypes": []}, {"NSSendTypes": ["public.file-url"]},
            {"NSSendTypes": ["public.file-url", "public.utf8-plain-text", "public.url"]},
            {"NSSendTypes": ["public.file-url", "public.file-url"]},
        ]:
            with self.subTest(change=change):
                info = fixture()
                info["NSServices"][0].update(change)
                self.info.write_bytes(plistlib.dumps(info))
                self.check(False)
        info = fixture()
        info["NSServices"] *= 2
        self.info.write_bytes(plistlib.dumps(info))
        self.check(False)

    def test_rejects_missing_malformed_oversized_and_redirected_metadata(self):
        self.check(False)
        for data in [b"<plist>", plistlib.dumps([]), b"x" * (1024 * 1024 + 1)]:
            self.info.write_bytes(data)
            self.check(False)
        target = self.app / "Other.plist"
        self.info.rename(target)
        target.write_bytes(plistlib.dumps(fixture()))
        self.info.symlink_to(target)
        self.check(False)
        self.info.unlink()
        os.mkfifo(self.info)
        self.check(False)

    def test_rejects_redirected_contents(self):
        self.info.write_bytes(plistlib.dumps(fixture()))
        target = self.app / "Other"
        self.info.parent.rename(target)
        self.info.parent.symlink_to(target, target_is_directory=True)
        self.check(False)

    def test_duplicate_selector_key_cannot_hide_a_conflicting_value(self):
        xml = plistlib.dumps(fixture())
        key = b"<key>NSMessage</key>"
        self.info.write_bytes(xml.replace(key, key + b"<string>other</string>" + key))
        self.check(False)

    def make_helper(self):
        helper = fixture()
        helper.pop("NSServices")
        helper.update(CFBundleIdentifier="ai.mference.app.installer", CFBundleExecutable="MferenceInstaller",
                      CFBundleName="Install Mference")
        self.info.write_bytes(plistlib.dumps(helper))
        archive = self.info.parent / "Resources/Mference.zip"
        archive.parent.mkdir()
        return archive

    def test_installer_checks_the_archived_plist_without_extraction(self):
        archive = self.make_helper()
        self.check(False)
        for change in [{}, {"CFBundleVersion": "88"}, {"NSServices": []}]:
            with zipfile.ZipFile(archive, "w", zipfile.ZIP_DEFLATED) as payload:
                payload.writestr("Mference.app/Contents/Info.plist", plistlib.dumps({**fixture(), **change}))
            original = archive.read_bytes()
            self.check(not change)
            self.assertEqual(archive.read_bytes(), original)
            self.assertEqual(list(archive.parent.iterdir()), [archive])

    def test_helper_rejects_redirected_or_oversized_members_and_wrong_build(self):
        archive = self.make_helper()
        data = plistlib.dumps(fixture())
        member = zipfile.ZipInfo("Mference.app/Contents/Info.plist")
        member.external_attr = 0o120777 << 16
        for name, contents in [(member, data), (member.filename, data + b" " * 1024**2),
                               ("Other.app/Contents/Info.plist", data)]:
            with zipfile.ZipFile(archive, "w") as payload:
                payload.writestr(name, contents)
            self.check(False)
        with zipfile.ZipFile(archive, "w") as payload:
            payload.writestr(member.filename, data)
        helper = plistlib.loads(self.info.read_bytes())
        helper["CFBundleVersion"] = "88"
        self.info.write_bytes(plistlib.dumps(helper))
        self.check(False)


if __name__ == "__main__":
    unittest.main()
