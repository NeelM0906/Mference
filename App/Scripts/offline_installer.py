#!/usr/bin/env python3
"""Build Mference's offline Mac installer from local, pinned files.

The regular bundle includes the notices and pins. Only this disk image carries
the weights. "build" never submits to Apple. "notarize-app" submits the signed
app alone. "finalize" submits a verified copy of the selected candidate DMG.
No command publishes a release.
"""

import argparse
import ctypes
import hashlib
import json
import os
from pathlib import Path
import plistlib
import re
import shutil
import stat
import subprocess
import sys
import tempfile
from urllib.parse import quote

APP = Path(__file__).resolve().parents[1]
ROOT = APP.parent
SOURCE = APP / "Scripts/OfflineInstaller"
APP_ID = "ai.mference.app"
DEV_ID = APP_ID + ".dev"
TEAM = "WJG99LR2KK"
DEVELOPER_ID = ("anchor apple generic and certificate 1[field.1.2.840.113635.100.6.2.6] exists "
                "and certificate leaf[field.1.2.840.113635.100.6.1.13] exists "
                f"and certificate leaf[subject.OU] = {TEAM}")
MIN_MEMORY_GIB = 16
HELPER = "Install Mference.app"


class BuildError(Exception):
    pass


def run(*args):
    return subprocess.run(args, check=True, stdout=subprocess.PIPE, text=True).stdout.strip()


def json_file(path, value):
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def engine_pins():
    # Compile the one Foundation-independent definition, without building,
    # loading or importing the engine or parsing Swift with a regex.
    with tempfile.TemporaryDirectory(prefix="mference-pins-") as work:
        tmp = Path(work)
        main = tmp / "main.swift"
        main.write_text("""
import Foundation
func file(_ value: ProductWeights.File) -> [String: Any] {
    ["fileName": value.fileName, "sizeBytes": value.sizeBytes, "sha256": value.sha256]
}
FileHandle.standardOutput.write(try JSONSerialization.data(withJSONObject: [
    "model": file(ProductWeights.gemmaR4), "vision": file(ProductWeights.gemmaR4Vision)
]))
""")
        run("/usr/bin/xcrun", "swiftc", "-module-cache-path", tmp / "cache",
            ROOT / "Sources/MferenceEngine/ProductWeights.swift", main, "-o", tmp / "pins")
        pins = json.loads(run(tmp / "pins"))
    for role, pin in pins.items():
        if (not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*\.gguf", pin["fileName"])
                or ("mmproj" in pin["fileName"].lower()) != (role == "vision")
                or not re.fullmatch("[a-f0-9]{64}", pin["sha256"]) or pin["sizeBytes"] <= 0):
            raise BuildError(f"Invalid engine pin for {role}")
    return pins


def prepare(resources):
    """App-only bundles keep licenses after the installation disk is ejected."""
    licenses = resources / "Licenses"
    licenses.mkdir()
    json_file(resources / "Gemma.json", engine_pins())
    for directory, names in [
        (SOURCE, ("Gemma.txt",)),
        (ROOT, ("LICENSE", "LICENSE-APACHE", "LICENSE-GGML", "LICENSE-MLX", "OPEN_SOURCE_LICENSES.md")),
        (ROOT / "Sources/LlamaCpp/vendoring", ("LICENSE-llama.cpp", "LICENSE-nlohmann-json")),
    ]:
        for name in names:
            shutil.copyfile(directory / name, licenses / name)

    checkouts = {p.name.lower(): p for p in (APP / ".build/checkouts").iterdir()}
    dependencies = {"swift-jinja": ROOT / "Vendor/swift-jinja"}
    for package in json.loads((APP / "Package.resolved").read_bytes())["pins"]:
        name = package["identity"]
        if name not in checkouts:
            raise BuildError(f"Missing {name} checkout. Build the app first.")
        dependencies[name] = checkouts[name]
    for name, directory in dependencies.items():
        dest = licenses / name
        dest.mkdir()
        files = [f for f in directory.glob("LICENSE*") if f.is_file()]
        if not files:
            raise BuildError(f"Missing license for {name}")
        for path in files + list(directory.glob("NOTICE*")):
            shutil.copyfile(path, dest / path.name)
        third_party = directory / "ThirdPartyLicenses"
        if third_party.is_dir():
            # SwiftPM marks checkout files read-only. Keep the staged copies
            # writable so bundle.sh can clear their metadata before signing.
            shutil.copytree(third_party, dest / third_party.name, copy_function=shutil.copyfile)


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as src:
        for block in iter(lambda: src.read(8 << 20), b""):
            h.update(block)
    return h.hexdigest()


def verify_models(folder, pins):
    for pin in pins.values():
        path = folder / pin["fileName"]
        info = path.lstat()
        if (not stat.S_ISREG(info.st_mode) or info.st_size != pin["sizeBytes"]
                or digest(path) != pin["sha256"] or path.lstat().st_ctime_ns != info.st_ctime_ns):
            raise BuildError(f"Failed to verify pinned weights at {path}")


def identity(lines, requested=None):
    for sha in re.findall(r'^\s*\d+\)\s+([0-9A-Fa-f]{40})\s+"Developer ID Application: .*? \('
                          + TEAM + r'\)"', lines, re.MULTILINE):
        if not requested or requested.upper() == sha.upper():
            return sha.upper()
    raise BuildError(f"Select a valid Developer ID Application SHA-1 for team {TEAM}")


def validate_info(info, release):
    version, number = info.get("CFBundleShortVersionString", ""), info.get("CFBundleVersion", "")
    if (info.get("CFBundleIdentifier") != (APP_ID if release else DEV_ID)
            or info.get("CFBundlePackageType") != "APPL" or info.get("CFBundleExecutable") != "Mference"
            or not re.fullmatch(r"\d+\.\d+\.\d+(?:-[a-zA-Z0-9.]+)?", version)
            or not re.fullmatch(r"[1-9]\d*", number)):
        raise BuildError("Invalid app identity, version or build for this installer")
    if release:
        if (info.get("SUFeedURL") != "https://neelm0906.github.io/Mference/appcast.xml"
                or not info.get("SUPublicEDKey") or info.get("SUVerifyUpdateBeforeExtraction") is not True
                or info.get("SUEnableAutomaticChecks") is not False or info.get("SUAutomaticallyUpdate") is not False
                or info.get("SUEnableSystemProfiling") is not False):
            raise BuildError("A release needs the signed Mference update configuration")
    elif "SUFeedURL" in info:
        raise BuildError("Development builds must have no update feed")
    return version, int(number)


def helper_identity(version, number, release):
    return dict(CFBundleIdentifier=(APP_ID if release else DEV_ID) + ".installer",
                CFBundlePackageType="APPL", CFBundleExecutable="MferenceInstaller",
                CFBundleVersion=str(number), CFBundleShortVersionString=version,
                LSMinimumSystemVersion="26.0")


def validate_helper(info, manifest, release):
    fields = helper_identity(manifest["version"], manifest["build"], release)
    if any(info.get(key) != value for key, value in fields.items()):
        raise BuildError("The installer identity or version does not match the included application")


def verify_signature(path, release, identifier=None):
    args = ["/usr/bin/codesign", "--verify", "--strict"]
    if identifier:
        args += ["--deep"]
    if release:
        requirement = (f'identifier "{identifier}" and ' if identifier else "") + DEVELOPER_ID
        args += ["-R=" + requirement]
    run(*args, path)


def check_build_paths(folder):
    """Scan just the staged app or helper code, before any upload."""
    if folder.is_symlink() or not folder.is_dir():
        raise BuildError("Expected a local product directory for the build path check")
    locations = {ROOT, Path.home(), Path(tempfile.gettempdir())}
    prefixes = set()
    for path in locations | {p.resolve() for p in locations}:
        if str(path) not in ("/", "/tmp", "/private/tmp"):
            prefixes.update((os.fsencode(path) + b"/", quote(str(path)).encode() + b"/"))
    for item in folder.rglob("*"):
        if item.is_symlink():
            if os.path.isabs(os.readlink(item)) or not item.resolve().is_relative_to(folder.resolve()):
                raise BuildError(f"Link outside the staged product at {item.relative_to(folder)}")
        elif item.suffix.lower() == ".gguf":
            raise BuildError("Unexpected weights in the app or helper code directory")
        elif item.is_file():
            data = item.read_bytes()
            if any(prefix in data for prefix in prefixes):
                raise BuildError(f"Local build path in {item.relative_to(folder)}. Rebuild before signing.")


def verify_app(app, release, pins, *, require_staple=True):
    info = plistlib.loads((app / "Contents/Info.plist").read_bytes())
    version = validate_info(info, release)
    resources = app / "Contents/Resources"
    if any(name.lower().endswith(".gguf") or name == "Mference.zip"
           for _, _, names in os.walk(app) for name in names):
        raise BuildError("The app contains embedded weights or another app archive. Rebuild the app bundle.")
    if json.loads((resources / "Gemma.json").read_bytes()) != pins:
        raise BuildError("The app's Gemma pins do not match the engine. Rebuild the app.")
    for name in ("Gemma.txt", "LICENSE-APACHE"):
        if not (resources / "Licenses" / name).stat().st_size:
            raise BuildError(f"Missing or empty {name} in the app licenses")
    if release:
        check_build_paths(app)
    verify_signature(app, release, info["CFBundleIdentifier"])
    if release and require_staple:
        run("/usr/bin/xcrun", "stapler", "validate", app)
        run("/usr/sbin/spctl", "--assess", "--type", "execute", "--verbose=2", app)
    return version


def size(path):
    return sum((Path(folder) / name).lstat().st_size for folder, _, names in os.walk(path) for name in names)


def package_payload(payload, app, models, pins, version, number):
    archive = payload / "Mference.zip"
    run("/usr/bin/ditto", "-c", "-k", "--keepParent", app, archive)
    for pin in pins.values():
        name = pin["fileName"]
        shutil.copyfile(models / name, payload / name)
    verify_models(payload, pins)
    shutil.copytree(app / "Contents/Resources/Licenses", payload / "Licenses")
    manifest = dict(pins, version=version, build=number, minimumMemoryGiB=MIN_MEMORY_GIB,
                    appBytes=size(app), archiveSHA256=digest(archive), archiveBytes=archive.stat().st_size)
    json_file(payload / "Offline.json", manifest)
    return manifest


def compile_helper():
    base = ["swift", "build", "--arch", "arm64", "-c", "release", "--package-path", SOURCE]
    run(*base, "-j", "4", "--product", "MferenceInstaller")
    return Path(run(*base, "--show-bin-path")) / "MferenceInstaller"


def create_image(source, image, title):
    # The deprecated folder creator can return with a writable image still
    # attached, preventing verification. Probe before writing anything.
    command = ["/usr/sbin/diskutil", "image", "create", "from"]
    probe = subprocess.run([*command, "--help"], capture_output=True, text=True)
    if probe.returncode == 0 and all(s in probe.stdout for s in ("--format", "--volumeName", "ULFO")):
        run(*command, "--format", "ULFO", "--volumeName", title, source, image)
    else:
        run("/usr/bin/hdiutil", "create", "-volname", title,
            "-srcfolder", source, "-fs", "APFS", "-format", "ULFO", image)


def make_image(image, source, app, models, pins, version, number, signer):
    release = signer != "-"
    info = helper_identity(version, number, release)
    helper = source / HELPER
    executable = helper / "Contents/MacOS/MferenceInstaller"
    payload = helper / "Contents/Resources"
    executable.parent.mkdir(parents=True)
    payload.mkdir()
    shutil.copy(compile_helper(), executable)
    run("/usr/bin/xcrun", "strip", "-S", executable)
    check_build_paths(executable.parent)
    shutil.copyfile(APP / "Resources/AppIcon.icns", payload / "AppIcon.icns")
    info.update(CFBundleName="Install Mference", CFBundleIconFile="AppIcon.icns", NSPrincipalClass="NSApplication")
    (helper / "Contents/Info.plist").write_bytes(plistlib.dumps(info))
    manifest = package_payload(payload, app, models, pins, version, number)
    flags = ["--options", "runtime", "--timestamp"] if release else ["--timestamp=none"]
    run("/usr/bin/codesign", "--force", "--sign", signer, *flags, helper)
    verify_signature(helper, release, info["CFBundleIdentifier"])
    create_image(source, image, f"Install Mference {version}")
    if release:
        run("/usr/bin/codesign", "--force", "--sign", signer, "--timestamp", image)
    return manifest


def verify_image(image, release, manifest):
    if release:
        verify_signature(image, release=True)
    run("/usr/bin/hdiutil", "verify", image)
    with tempfile.TemporaryDirectory(prefix="mference-verify-") as tmp:
        mount = Path(tmp) / "disk"
        mount.mkdir()
        run("/usr/bin/hdiutil", "attach", "-readonly", "-nobrowse", "-noautoopen",
            "-mountpoint", mount, image)
        try:
            helper = mount / HELPER
            verify_signature(helper, release, (APP_ID if release else DEV_ID) + ".installer")
            check_build_paths(helper / "Contents/MacOS")
            validate_helper(plistlib.loads((helper / "Contents/Info.plist").read_bytes()), manifest, release)
            payload = helper / "Contents/Resources"
            actual = json.loads((payload / "Offline.json").read_bytes())
            if actual != manifest:
                raise BuildError("Unexpected manifest in the disk image")
            pins = {k: manifest[k] for k in ("model", "vision")}
            verify_models(payload, pins)
            archive = payload / "Mference.zip"
            if archive.stat().st_size != manifest["archiveBytes"] or digest(archive) != manifest["archiveSHA256"]:
                raise BuildError("Incorrect app archive in the disk image")
            run("/usr/bin/ditto", "-x", "-k", archive, tmp)
            version = verify_app(Path(tmp) / "Mference.app", release, pins)
            if version != (manifest["version"], manifest["build"]):
                raise BuildError("The archived app version differs from the installer")
            if release:
                return digest(Path(tmp) / "Mference.app/Contents/MacOS/Mference")
        finally:
            run("/usr/bin/hdiutil", "detach", mount)


def submit_to_apple(artifact):
    profile = os.environ.get("MFERENCE_NOTARY_PROFILE") or "mference-notary"
    result = json.loads(run("/usr/bin/xcrun", "notarytool", "submit", artifact, "--keychain-profile", profile,
                            "--wait", "--output-format", "json"))
    if result.get("status") != "Accepted" or not re.fullmatch("[a-zA-Z0-9-]{1,128}", result.get("id") or ""):
        raise BuildError(f"Apple returned {result.get('status')} for submission {result.get('id')}")
    return result["id"]


def notarize(image):
    submission = submit_to_apple(image)
    run("/usr/bin/xcrun", "stapler", "staple", image)
    run("/usr/bin/xcrun", "stapler", "validate", image)
    run("/usr/sbin/spctl", "--assess", "--type", "open", "--context", "context:primary-signature",
        "--verbose=2", image)
    return submission


def check_output(output):
    if output.exists() or output.is_symlink():
        raise BuildError(f"Choose a new output folder. Keeping {output} unchanged.")
    output.parent.mkdir(parents=True, exist_ok=True)


def deliver(image, output, receipt):
    sha = digest(image)
    image.with_suffix(".dmg.sha256").write_text(f"{sha}  {image.name}\n")
    json_file(image.parent / "INSTALLER.json", dict(receipt, image=image.name, sha256=sha))
    # Do not clobber even an empty directory created during a concurrent build.
    rename = ctypes.CDLL(None, use_errno=True).renamex_np
    if rename(os.fsencode(image.parent), os.fsencode(output), 4) != 0:  # RENAME_EXCL
        raise BuildError(f"Cannot publish into {output}. {os.strerror(ctypes.get_errno())}")
    print(output / image.name)
    print(f"SHA-256 {sha}")


def revision():
    return dict(commit=run("git", "-C", ROOT, "rev-parse", "HEAD"),
                dirty=bool(run("git", "-C", ROOT, "status", "--porcelain")))


def notarize_app():
    """Only the app signed by bundle.sh --developer-id, before DMG assembly."""
    start = revision()
    if start["dirty"]:
        raise BuildError("Notarize the app from a clean checkout")
    app = APP / "build/Mference.app"
    source = plistlib.loads((APP / "Resources/Info.plist").read_bytes())
    version, number = validate_info(source, release=True)
    pins = engine_pins()

    def verified_binary(bundle):
        if bundle.resolve() != APP.resolve() / bundle.relative_to(APP) or not bundle.is_dir():
            raise BuildError("Expected a local Mference.app bundle and no links in the build path")
        if plistlib.loads((bundle / "Contents/Info.plist").read_bytes()) != source:
            raise BuildError("The app does not match the checkout's Info.plist. Rebuild the release bundle.")
        verify_app(bundle, True, pins, require_staple=False)
        # A signed executable binds its resource seal. Check the same signed
        # binary was archived and remains in place before stapling.
        return digest(bundle / "Contents/MacOS/Mference")

    binary = verified_binary(app)
    with tempfile.TemporaryDirectory(prefix=".mference-notary-", dir=app.parent) as work:
        archive = Path(work) / "Mference.zip"
        extracted = Path(work) / "checked"
        run("/usr/bin/ditto", "-c", "-k", "--keepParent", app, archive)
        run("/usr/bin/ditto", "-x", "-k", archive, extracted)
        if verified_binary(extracted / app.name) != binary or verified_binary(app) != binary:
            raise BuildError("The signed application changed during archiving")
        archive_sha = digest(archive)
        if revision() != start:
            raise BuildError("The checkout changed before submission")
        print(f"Submitting signed Mference {version} ({number}) to Apple…", flush=True)
        submission = submit_to_apple(archive)
    print(f"Apple accepted application submission {submission}", flush=True)
    record = app.parent / f"APP-NOTARIZATION-{submission}.json"
    with record.open("x", encoding="utf-8") as stream:
        json.dump(dict(start, submission=submission, version=version, build=number, archiveSHA256=archive_sha,
                       executableSHA256=binary), stream, sort_keys=True, indent=2)
        stream.write("\n")
    if revision() != start or verified_binary(app) != binary:
        raise BuildError("The checkout or signed app changed during notarization. The app was not stapled.")
    run("/usr/bin/xcrun", "stapler", "staple", app)
    verify_app(app, True, pins)
    print(f"Application ticket and Gatekeeper assessment verified. Receipt at {record}")
    return record


def app_proof(app, start, version, number):
    # A stapled bundle may come from an earlier commit with the same version and pins.
    expected = dict(start, version=version, build=number, executableSHA256=digest(app / "Contents/MacOS/Mference"))
    for path in sorted(app.parent.glob("APP-NOTARIZATION-*.json")):
        if path.is_symlink() or not path.is_file():
            continue
        try:
            record = json.loads(path.read_bytes())
        except ValueError:
            continue
        if not isinstance(record, dict) or any(record.get(key) != value for key, value in expected.items()):
            continue
        submission = record.get("submission")
        if submission and path.name == f"APP-NOTARIZATION-{submission}.json":
            return dict(appSubmission=submission, executableSHA256=expected["executableSHA256"])
    raise BuildError("No matching notarize-app receipt for this executable and revision in App/build")


def check_packaged_app(image, manifest, proof):
    actual = verify_image(image, True, manifest)
    if not proof.get("appSubmission") or actual != proof.get("executableSHA256"):
        raise BuildError("The packaged executable does not match the notarized app receipt")


def build(models, output, release):
    if output:
        check_output(output)
    app = APP / "build/Mference.app"
    pins = engine_pins()
    version, number = verify_app(app, release, pins)
    source = plistlib.loads((APP / "Resources/Info.plist").read_bytes())
    if (version, number) != validate_info(source, release=True):
        raise BuildError("Rebuild the app with the current version and build number")
    channel = "candidate" if release else "development"
    if output is None:
        output = APP / f"build/offline/{version}-{number}-{channel}"
        check_output(output)
    start = revision()
    if release and start["dirty"]:
        raise BuildError("Build signed candidates from a clean checkout")
    proof = app_proof(app, start, version, number) if release else {}
    expected = size(app) + sum(pin["sizeBytes"] for pin in pins.values())
    if shutil.disk_usage(output.parent).free < 3 * expected + (1 << 30):
        raise BuildError("Need room for the staged payload, disk image and verification")
    print("Checking the local Gemma model and image projector…", flush=True)
    verify_models(models, pins)
    signer = "-"
    if release:
        signer = identity(run("/usr/bin/security", "find-identity", "-v", "-p", "codesigning"),
                          os.environ.get("MFERENCE_SIGN_IDENTITY"))
    with tempfile.TemporaryDirectory(dir=output.parent, prefix=".mference-build-") as work:
        products = Path(work) / "products"
        products.mkdir()
        image = products / f"Mference-{version}-{number}-offline-{channel}.dmg"
        print("Building the installer and disk image…", flush=True)
        manifest = make_image(image, Path(work) / "source", app, models, pins, version, number, signer)
        print("Checking the disk image and extracted app…", flush=True)
        if release:
            check_packaged_app(image, manifest, proof)
        else:
            verify_image(image, False, manifest)
        if release and revision() != start:
            raise BuildError("The checkout changed during packaging")
        deliver(image, output, dict(start, channel=channel, manifest=manifest, **proof))


def finalize(candidate, output):
    check_output(output)
    if candidate.is_symlink() or not candidate.is_file() or not candidate.name.endswith("-candidate.dmg"):
        raise BuildError("Select a signed candidate DMG")
    receipt = json.loads((candidate.parent / "INSTALLER.json").read_bytes())
    if receipt.get("channel") != "candidate" or receipt.get("image") != candidate.name:
        raise BuildError("Select the signed candidate from its original build folder")
    with tempfile.TemporaryDirectory(dir=output.parent, prefix=".mference-release-") as work:
        products = Path(work) / "products"
        products.mkdir()
        image = products / candidate.name.replace("-candidate.dmg", ".dmg")
        shutil.copyfile(candidate, image)
        if digest(image) != receipt.get("sha256"):
            raise BuildError("Candidate hash mismatch")
        if receipt.get("dirty") is not False or revision() != {"commit": receipt.get("commit"), "dirty": False}:
            raise BuildError("Use the clean checkout that produced the signed candidate")
        manifest = receipt["manifest"]
        for role, pin in engine_pins().items():
            if manifest[role] != pin:
                raise BuildError("Candidate uses different model pins")
        check_packaged_app(image, manifest, receipt)
        submission = notarize(image)
        check_packaged_app(image, manifest, receipt)
        deliver(image, output, dict(receipt, channel="release", submission=submission,
                                    candidateSHA256=receipt["sha256"]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)
    application = commands.add_parser("prepare", help="Add pins and notices to a fresh app staging directory")
    application.add_argument("resources", type=Path)
    inspect = commands.add_parser("check-paths", help="Reject a checkout path in a staged release app")
    inspect.add_argument("bundle", type=Path)
    commands.add_parser("notarize-app", help="Submit only the signed App/build/Mference.app to Apple and staple it")
    package = commands.add_parser("build", help="Verify local inputs and build a DMG without submitting it")
    package.add_argument("--model-dir", type=Path, required=True)
    package.add_argument("--output", type=Path, help="New directory for the DMG and verification records")
    mode = package.add_mutually_exclusive_group(required=True)
    mode.add_argument("--development", action="store_true", help="Local testing only, ad hoc installer signature")
    mode.add_argument("--developer-id", action="store_true", help="Sign a candidate using a stapled release app")
    upload = commands.add_parser("finalize", help="Submit a signed candidate to Apple and staple a new release copy")
    upload.add_argument("candidate", type=Path)
    upload.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    try:
        if args.action == "prepare":
            prepare(args.resources)
        elif args.action == "check-paths":
            check_build_paths(args.bundle)
        elif args.action == "notarize-app":
            notarize_app()
        elif args.action == "build":
            build(args.model_dir, args.output, args.developer_id)
        else:
            finalize(args.candidate, args.output)
    except (BuildError, OSError, ValueError, KeyError, TypeError, subprocess.CalledProcessError,
            plistlib.InvalidFileException) as exc:
        parser.exit(1, f"offline_installer.py: {exc}\n")


if __name__ == "__main__":
    main()
