"""Check release plist declarations in an already mounted product or offline helper.

Pass the physical path to Mference.app or Install Mference.app and the
expected version and build from the release. No mounting or extraction.
Only metadata is checked. Signing, payload integrity, permissions and actual
Services registration or model behavior require separate release checks.
"""
import argparse
from contextlib import ExitStack
import os
from pathlib import Path
import plistlib
import re
import stat
import sys
import zipfile


MAX_PLIST = 1024 * 1024
PRODUCT_PLIST = "Mference.app/Contents/Info.plist"


class CheckError(Exception):
    pass


class PlistDictionary(dict):
    def __setitem__(self, key, value):
        if key in self:
            raise CheckError("Duplicate plist key")
        super().__setitem__(key, value)


def open_file(stack, path):
    """Open a fixed metadata path read-only without following links or blocking on a FIFO."""
    directory = None
    for name in path.parts[:-1]:
        directory = os.open(name, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=directory)
        stack.callback(os.close, directory)
    fd = os.open(path.name, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=directory)
    file = stack.enter_context(os.fdopen(fd, "rb"))
    if not stat.S_ISREG(os.fstat(fd).st_mode):
        raise CheckError("Expected a regular metadata file")
    return file


def read_plist(file):
    data = file.read(MAX_PLIST + 1)
    if len(data) > MAX_PLIST:
        raise CheckError("Info.plist exceeds the metadata size limit")
    info = plistlib.loads(data, dict_type=PlistDictionary)
    if not isinstance(info, dict):
        raise CheckError("Expected a plist dictionary")
    return info


def archived_info(stack, app):
    archive = open_file(stack, app / "Contents/Resources/Mference.zip")
    with zipfile.ZipFile(archive) as payload:
        entries = [item for item in payload.infolist() if item.filename == PRODUCT_PLIST]
        if len(entries) != 1:
            raise CheckError("Expected exactly one product Info.plist in Mference.zip")
        entry = entries[0]
        if (entry.file_size > MAX_PLIST or entry.compress_size > 2 * MAX_PLIST
                or entry.compress_type not in (zipfile.ZIP_STORED, zipfile.ZIP_DEFLATED)
                or stat.S_IFMT(entry.external_attr >> 16) not in (0, stat.S_IFREG)):
            raise CheckError("Invalid archived product Info.plist")
        with payload.open(entry) as file:
            return read_plist(file)


def check_identity(info, version, build, helper=False):
    expected = {
        "CFBundleIdentifier": "ai.mference.app.installer" if helper else "ai.mference.app",
        "CFBundleName": "Install Mference" if helper else "Mference",
        "CFBundleExecutable": "MferenceInstaller" if helper else "Mference",
        "CFBundlePackageType": "APPL", "LSMinimumSystemVersion": "26.0",
        "CFBundleShortVersionString": version, "CFBundleVersion": build,
    }
    for key, value in expected.items():
        if info.get(key) != value:
            raise CheckError(f"Unexpected {key} in {'installer' if helper else 'product'}")


def check_selection(info):
    services = info.get("NSServices")
    if not isinstance(services, list) or len(services) != 1 or not isinstance(services[0], dict):
        raise CheckError("Expected one Ask Mference service")
    service = services[0]
    types = ["public.file-url", "public.utf8-plain-text"]
    if (service.get("NSMessage") != "askSelection" or service.get("NSPortName") != "Mference"
            or service.get("NSMenuItem") != {"default": "Ask Mference"}
            or service.get("NSSendTypes") not in (types, types[::-1]) or "NSReturnTypes" in service):
        raise CheckError("Unexpected Ask Mference service declaration")
    # Reading Mail requires Full Disk Access, which has no usage string.
    for key in ("NSCalendarsFullAccessUsageDescription", "NSCalendarsUsageDescription"):
        if not isinstance(info.get(key), str) or not info[key].strip():
            raise CheckError(f"Missing or empty {key}")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("app", type=Path, help="Absolute physical path to the mounted .app")
    parser.add_argument("--version", required=True)
    parser.add_argument("--build", required=True)
    args = parser.parse_args(argv)
    if not args.app.is_absolute() or ".." in args.app.parts or args.app.suffix != ".app":
        parser.error("Use an absolute .app path without parent traversal")
    if (not re.fullmatch(r"[0-9]+\.[0-9]+\.[0-9]+(?:-[a-zA-Z0-9.]+)?", args.version)
            or not re.fullmatch(r"[1-9][0-9]*", args.build)):
        parser.error("Supply the expected release version and positive build number")
    try:
        with ExitStack() as stack:
            info = read_plist(open_file(stack, args.app / "Contents/Info.plist"))
            helper = info.get("CFBundleIdentifier") == "ai.mference.app.installer"
            if helper:
                check_identity(info, args.version, args.build, helper=True)
                info = archived_info(stack, args.app)
            check_identity(info, args.version, args.build)
            check_selection(info)
    except CheckError as error:
        print(f"Selected bundle metadata failed: {error}", file=sys.stderr)
        return 1
    except Exception as error:
        # Keep parser errors, paths and plist values out of shared release logs.
        print(f"Cannot read bundle metadata ({type(error).__name__})", file=sys.stderr)
        return 1
    layout = "archived" if helper else "standalone"
    print(f"SELECTED_BUNDLE_METADATA_OK {layout} {args.version} build {args.build} "
          "Ask Mference + Calendar descriptions only")
    return 0


if __name__ == "__main__":
    sys.exit(main())
