#!/usr/bin/env python3
"""Verify a source tree against its bundled llama.cpp manifest, offline.

Works in a source archive without .git, Swift, Metal or model files. The
manifest itself is a local record. Use vendor.sh --check against upstream
to independently authenticate the inputs at the named commit.
"""
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile


LOCAL = {"include/module.modulemap", "include/mference_mtp.h", "shim/mference_mtp.cpp",
         "shim/mference_prefix.cpp", "shim/mference_qsa.h", "shim/mference_pager.h"}


def patch_series(text):
    names = text.splitlines()
    if (not names or len(set(names)) != len(names)
            or any(not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9._-]*\.patch", name) for name in names)):
        raise ValueError("invalid or duplicate patch in vendoring/patches.txt")
    return names


def digest(data):
    return hashlib.sha256(data).hexdigest()


def sources(text):
    lines = text.splitlines()
    header = re.fullmatch(r"# llama\.cpp ([0-9a-f]{40}), vendored by vendoring/vendor\.sh\.", lines[0] if lines else "")
    if not header:
        raise ValueError("invalid upstream pin")
    upstream = {}
    for line in lines:
        if line.startswith("#"):
            continue
        row = re.fullmatch(r"([0-9a-f]{64})  (\S+)  \S+", line)
        if not row or row[2] in upstream or row[2] in LOCAL:
            raise ValueError("invalid or duplicate UPSTREAM.sha256 entry")
        upstream[row[2]] = row[1]
    if not upstream:
        raise ValueError("empty UPSTREAM.sha256")
    return header[1], upstream


def inventory(root):
    files = set()
    for path in root.rglob("*"):
        name = path.relative_to(root).as_posix()
        if path.is_symlink() or not (path.is_file() or path.is_dir()):
            raise ValueError(f"expected regular source file or directory: {name}")
        if path.is_file() and path.name != ".DS_Store":
            files.add(name)
    return files


def check_files(actual, expected, stage):
    different = sorted(set(actual) ^ set(expected))
    if different:
        raise ValueError(f"unexpected or missing {stage}: {', '.join(different[:8])}")


def compare(root, expected, stage):
    check_files(inventory(root), expected, stage)
    for name, sha in expected.items():
        if digest((root / name).read_bytes()) != sha:
            raise ValueError(f"{stage} mismatch: {name}")


def apply(directory, patch, reverse=False):
    flags = ["--reverse", "--whitespace=nowarn"] if reverse else ["--whitespace=error"]
    # No checkout, global git configuration or inherited Git working tree.
    env = {k: v for k, v in os.environ.items() if not k.startswith("GIT_")}
    env.update(GIT_CONFIG_NOSYSTEM="1", GIT_CONFIG_GLOBAL=os.devnull,
               GIT_CEILING_DIRECTORIES=str(directory.parent))
    result = subprocess.run(["git", "apply", "--no-index", *flags, str(patch)],
                            cwd=directory, env=env, text=True, capture_output=True)
    if result.returncode:
        raise ValueError(f"cannot {'reverse' if reverse else 'apply'} {patch.name}: {result.stderr.strip()}")


def verify(target):
    target = target.resolve()
    vendor = target / "vendoring"
    names = inventory(target)
    patches = patch_series((vendor / "patches.txt").read_text())
    check_files({name for name in names if name.endswith(".patch")},
                {"vendoring/" + name for name in patches}, "patch")
    manifest = (vendor / "UPSTREAM.sha256").read_bytes()
    pin, upstream = sources(manifest.decode())
    if "PIN=" + pin not in (vendor / "vendor.sh").read_text().splitlines():
        raise ValueError("upstream pin mismatch")
    compiled_names = {name for name in names if not name.startswith("vendoring/")}
    check_files(compiled_names, upstream.keys() | LOCAL, "source")
    compiled = {name: digest((target / name).read_bytes()) for name in compiled_names}

    with tempfile.TemporaryDirectory(prefix="mference-engine-") as temp:
        # Only duplicate the vendored inputs, never the user's repository.
        staged = Path(temp) / "sources"
        for name in upstream:
            path = staged / name
            path.parent.mkdir(exist_ok=True, parents=True)
            shutil.copyfile(target / name, path)
        for name in reversed(patches):
            apply(staged, vendor / name, reverse=True)
        compare(staged, upstream, "unpatched input")
        for name in patches:
            apply(staged, vendor / name)
        compare(staged, {name: compiled[name] for name in upstream}, "reapplied patch")

    # Match the resource names used by SwiftPM and verify_precompiled_metal.py.
    metal = {name.split("ggml-metal/", 1)[1]: sha for name, sha in compiled.items()
             if name.startswith("ggml/src/ggml-metal/kernels/") and name.endswith((".metal", ".h"))}
    for name in ["ggml/src/ggml-common.h", "ggml/src/ggml-metal/ggml-metal-impl.h"]:
        metal[Path(name).name] = compiled[name]
    return {
        "upstream_commit": pin,
        "upstream_files": len(upstream),
        "manifest_sha256": digest(manifest),
        "patches": [{"name": name, "sha256": digest((vendor / name).read_bytes())} for name in patches],
        "llama_cpp_sha256": digest(json.dumps(compiled, sort_keys=True).encode()),
        "source_manifest": digest(json.dumps(metal, sort_keys=True).encode()),
    }


if __name__ == "__main__":
    try:
        receipt = verify(Path(__file__).resolve().parents[1] / "Sources/LlamaCpp")
    except (OSError, ValueError) as error:
        sys.exit(f"Engine source check failed: {error}")
    print(json.dumps(receipt, indent=2, sort_keys=True))
