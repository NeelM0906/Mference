"""Compare the same synthetic ggml graphs before and after packaging Metal libraries.

First build and test LlamaCppTests using Scripts/test.sh. This supplemental
check only runs an isolated copy of that fixture, never the app or a model.
"""

import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import tempfile


ROOT = Path(__file__).resolve().parents[1]
FILTER = "PrefillTileTests|SwiftQwenProjectionTests|SparseScratchTests|LlamaCppSmokeTests"
LIBRARIES = ("default.metallib", "ggml-tensor.metallib")
CASES = {f"prefill-{q}-{shape}" for q in ("q4_k", "q5_k", "q6_k")
         for shape in ("1024-256", "2051-303")} | {
    "attention-f16", "attention-q8_0", "attention-q4_0",
    "routed-iq2_s-1", "routed-iq2_s-257", "table-iq4_nl",
}


def source_digest(root):
    manifest = {str(p.relative_to(root)): hashlib.sha256(p.read_bytes()).hexdigest()
                for p in root.rglob("*") if p.suffix in {".h", ".metal"}}
    if not {"ggml-common.h", "ggml-metal-impl.h", "kernels/mul_mm.metal"}.issubset(manifest):
        raise ValueError(f"Missing fallback Metal resources under {root}")
    return hashlib.sha256(json.dumps(manifest, sort_keys=True).encode()).hexdigest()


def compare(resources, source, compiled, malformed):
    loader = f"ggml_metal_library_init: loading '{resources}/default.metallib'"
    for mode, text in (("Source", source), ("Recovery", malformed)):
        if (f"ggml_metal_library_init: loading '{resources}/kernels/mul_mm.metal'" not in text
                or not re.search(r"ggml_metal_library_compile_all: loaded \d+ libraries from source", text)):
            raise ValueError(f"{mode} pass did not compile the relocated kernel resources")
    if loader in source or loader not in malformed or "could not load default.metallib" not in malformed:
        raise ValueError("Malformed pass did not exercise the default.metallib error path")
    if (loader not in compiled
            or "ggml_metal_library_init: loaded in " not in compiled
            or "ggml_metal_library_compile_all:" in compiled or "loading kernel sources" in compiled
            or ".metal'" in compiled or "ggml-tensor.metallib not found" in compiled):
        raise ValueError("Precompiled pass lacks loader evidence or fell back to kernel sources")
    tensor = re.compile(r"ggml_metal_device_init: has tensor\s+= (true|false)")
    flags = set(tensor.findall(source))
    if len(flags) != 1 or any(flags != set(tensor.findall(text)) for text in (compiled, malformed)):
        raise ValueError("Missing or mismatched tensor API capability")
    if "true" in flags and f"ggml_metal_library_init: loaded '{resources}/ggml-tensor.metallib'" not in compiled:
        raise ValueError("Tensor-capable device did not load the packaged tensor kernels")

    def digests(text):
        rows = re.findall(r"MF_METAL_RESULT ([\w-]+) ([0-9a-f]{64})\b", text)
        result = dict(rows)
        if len(rows) != len(CASES) or result.keys() != CASES:
            raise ValueError(f"Missing or duplicated output digests ({len(rows)} records, "
                             f"unexpected or absent keys {sorted(CASES ^ result.keys())})")
        return result

    expected = digests(source)
    for mode, text in (("Compiled", compiled), ("Recovery", malformed)):
        actual = digests(text)
        different = sorted(key for key in CASES if expected[key] != actual[key])
        if different:
            raise ValueError(f"{mode} Metal output bytes changed for {different}")
    return {"tensor_api": "true" in flags, "digests": expected}


def fixture_runner():
    swift = Path(subprocess.check_output(["xcrun", "--find", "swift-test"], text=True).strip())
    platform = subprocess.check_output(["xcrun", "--sdk", "macosx", "--show-sdk-platform-path"], text=True)
    developer = Path(platform.strip()) / "Developer"
    # SwiftPM normally supplies the XCTest and Swift Testing framework paths.
    env = dict(os.environ)
    env["DYLD_FRAMEWORK_PATH"] = str(developer / "Library/Frameworks")
    env["DYLD_LIBRARY_PATH"] = str(developer / "usr/lib")
    return swift.parents[1] / "libexec/swift/pm/swiftpm-testing-helper", env


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("libraries", type=Path, help="Packaged Metal resource directory")
    parser.add_argument("output", type=Path, help="Directory for source, compiled and recovery logs and parity.json")
    parser.add_argument("--bundle", type=Path, default=ROOT / ".build/debug/LlamaCppTests.xctest")
    args = parser.parse_args()
    args.output.mkdir(exist_ok=True, parents=True)
    receipt = args.output / "parity.json"
    receipt.write_text('{"verified":false}\n')
    helper, env = fixture_runner()
    with tempfile.TemporaryDirectory(dir=args.output.resolve(), prefix="fixture-") as directory:
        fixture = shutil.copytree(args.bundle, Path(directory) / "LlamaCppTests.xctest")
        resources = fixture / "Contents/Resources/Mference_LlamaCpp.bundle/Contents/Resources"
        binary = fixture / "Contents/MacOS/LlamaCppTests"
        if any(resources.glob("*.metallib")):
            raise ValueError("Build a source-only LlamaCppTests fixture first")
        sources = source_digest(resources)
        if sources != source_digest(args.libraries):
            raise ValueError("Packaged fallback sources differ from the tested resources")

        def run(mode):
            log = args.output / f"{mode}.log"
            with log.open("wb") as stream:
                status = subprocess.run([helper, "--test-bundle-path", binary, "--no-parallel", "--filter",
                                         FILTER, binary, "--testing-library", "swift-testing"],
                                        stdout=stream, stderr=subprocess.STDOUT, cwd=directory, env=env)
            if status.returncode:
                raise SystemExit(f"{mode} fixture returned {status.returncode}. See {log}")
            return log.read_text()

        original = run("source")
        hashes = {}
        for name in LIBRARIES:
            path = Path(shutil.copyfile(args.libraries / name, resources / name))
            hashes[name] = hashlib.sha256(path.read_bytes()).hexdigest()
        compiled = run("compiled")
        # Keep the magic and deliberately truncate the rest of the header.
        # Only the temporary copy changes. Both the original binary and the
        # SwiftPM resources remain intact.
        (resources / "default.metallib").write_bytes(b"MTLB" + bytes(28))
        result = compare(resources, original, compiled, run("malformed"))
        result["libraries"] = hashes
        result["source_manifest"] = sources
        result["verified"] = True
        receipt.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
        print(f"{len(CASES)} matching result digests across three modes. Tensor API active: {result['tensor_api']}.")


if __name__ == "__main__":
    main()
