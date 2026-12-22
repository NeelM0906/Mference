#!/usr/bin/env python3
"""Stage an isolated MferenceServer release for gguf_pair.py. Never starts the server."""

import argparse
from contextlib import contextmanager
import hashlib
import json
import os
from pathlib import Path
import shutil
import stat
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
APP_SCRIPTS = ROOT / "App/Scripts"
RESOURCES = Path("Mference_LlamaCpp.bundle/Contents/Resources")
LIBRARIES = ("default.metallib", "ggml-tensor.metallib")


def directory(root):
    if not stat.S_ISDIR(root.lstat().st_mode):
        raise ValueError(f"Expected a real directory at {root}")


def files(root):
    """Only traverse real directories and regular files inside a resource bundle."""
    directory(root)
    for path in sorted(root.iterdir()):
        mode = path.lstat().st_mode
        if stat.S_ISDIR(mode):
            yield from files(path)
        elif stat.S_ISREG(mode):
            yield path
        else:
            raise ValueError(f"Refusing symlink or special resource {path}")


@contextmanager
def regular_file(path):
    with os.fdopen(os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK), "rb") as stream:
        if not stat.S_ISREG(os.fstat(stream.fileno()).st_mode):
            raise ValueError(f"Expected a regular file at {path}")
        yield stream


def copy(source, target):
    target.parent.mkdir(parents=True, exist_ok=True)
    with regular_file(source) as src, target.open("xb") as dst:
        shutil.copyfileobj(src, dst, 1024**2)
        os.fchmod(dst.fileno(), os.fstat(src.fileno()).st_mode & 0o777)


def sha(path):
    digest = hashlib.sha256()
    with regular_file(path) as stream:
        for chunk in iter(lambda: stream.read(1024**2), b""):
            digest.update(chunk)
    return digest.hexdigest()


def sources(root, *, compiled=False):
    manifest = {}
    for path in files(root):
        name = path.relative_to(root).as_posix()
        if path.suffix in (".metal", ".h"):
            manifest[name] = sha(path)
        elif not compiled or name not in LIBRARIES:
            raise ValueError(f"Unexpected GGML resource {path}. Use source-only SwiftPM products.")
    required = {"ggml-common.h", "ggml-metal-impl.h", "kernels/common.h", "kernels/conv.metal",
                "kernels/fa_tensor.metal", "kernels/mul_mm.metal", "kernels/mul_mm_tensor.metal",
                "kernels/mul_mv.metal", "kernels/norm.metal"}
    if missing := required.difference(manifest):
        raise ValueError(f"Incomplete Metal sources under {root}. Missing {', '.join(sorted(missing))}")
    return manifest


def donor_resources(root, out):
    # Check every component even when given the full inner bundle path.
    inner = root.parts[-len(RESOURCES.parts):] == RESOURCES.parts
    if inner:
        root = root.parents[len(RESOURCES.parts) - 1]
    directory(root)
    protected = root.parent.parent if root.parent.parent.suffix == ".app" else root
    if protected.resolve() in out.parents:
        raise ValueError("Choose an --out directory outside the donor resources and app.")
    if inner or os.path.lexists(root / RESOURCES.parts[0]):
        for component in RESOURCES.parts:
            root = root / component
            directory(root)
    return root


def stage(args):
    # SwiftPM's .build/release is itself a symlink to the platform products.
    products = args.products.expanduser().resolve()
    if not os.path.lexists(products / "MferenceServer"):
        raise ValueError(f"No server in {products}. Run swift build -c release --product MferenceServer or set --products.")
    out = args.out.expanduser().absolute()
    if os.path.lexists(out):
        raise FileExistsError(f"Already exists: {out}. Choose a fresh --out directory.")
    out = out.resolve()
    donor = donor_resources(args.compiled_resources.expanduser(), out) if args.compiled_resources else None
    if products in out.parents:
        raise ValueError("Choose an --out directory outside the input products and resources.")
    out.mkdir(mode=0o700, parents=True)
    try:
        server = products / "MferenceServer"
        copy(server, out / server.name)
        if not os.access(out / server.name, os.X_OK):
            raise ValueError(f"Expected an executable: {server}")
        for bundle in products.glob("*.bundle"):
            if "Tests" in bundle.name or bundle.name.endswith("Test.bundle"):
                continue
            for file in files(bundle):
                copy(file, out / file.relative_to(products))
        resources = out / RESOURCES
        expected = sources(resources)
        if donor:
            if expected != sources(donor, compiled=True):
                raise ValueError("Metal source files differ. Use libraries built from these exact sources.")
            for name in LIBRARIES:
                copy(donor / name, resources / name)
        elif args.metal_tools:
            subprocess.run([sys.executable, "-B", str(APP_SCRIPTS / "compile_metal.py"),
                            "--tools", str(args.metal_tools.expanduser()), str(resources)], check=True)
        if not args.source_only:
            if sources(resources, compiled=True) != expected:
                raise ValueError("Metal sources changed while staging")
            for name in LIBRARIES:
                with regular_file(resources / name) as stream:
                    if stream.read(4) != b"MTLB":
                        raise ValueError(f"Invalid Metal library: {name}")
            verifier = args.verifier or APP_SCRIPTS / "VerifyMetalLibrary.swift"
            subprocess.run(["xcrun", "swift", str(verifier.expanduser()), str(resources)], check=True)

        pins = {p.relative_to(out).as_posix(): sha(p) for p in files(out)}
        if pins[server.name] != sha(server):
            raise ValueError("Server changed while staging. Finish the release build and retry.")
        with (out / "staged.json").open("x") as receipt:
            json.dump(pins, receipt, indent=2, sort_keys=True)
            receipt.write("\n")
    except BaseException:
        shutil.rmtree(out)
        raise
    return out


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--products", type=Path, default=ROOT / ".build/release",
                        help="SwiftPM products containing MferenceServer and bundles (default .build/release)")
    parser.add_argument("--out", type=Path, required=True, help="New directory for --control or --candidate")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--metal-tools", type=Path, help="Compile the staged copy using this Metal toolchain usr/bin")
    mode.add_argument("--compiled-resources", type=Path, help="Reuse a matching app's Contents/Resources or GGML resources")
    mode.add_argument("--source-only", action="store_true", help="Use the engine's runtime Metal compilation")
    parser.add_argument("--verifier", type=Path, help="Run this trusted VerifyMetalLibrary.swift from the target revision")
    args = parser.parse_args(argv)
    if args.source_only and args.verifier:
        parser.error("--verifier requires --metal-tools or --compiled-resources")
    try:
        out = stage(args)
    except (OSError, ValueError, subprocess.CalledProcessError) as error:
        parser.error(str(error))
    print(f"Staged {'source-only' if args.source_only else 'verified precompiled'} server in {out}")


if __name__ == "__main__":
    main()
