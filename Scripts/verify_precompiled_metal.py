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
FILTER = ("PrefillTileTests|SwiftQwenProjectionTests|SparseScratchTests|LlamaCppSmokeTests|"
          "GemmaAttentionTests|GemmaResidualTests|MiniCPMProjectionTests|MiniCPMReductionTests|"
          "IQPrefillTests|IQDecodeTests")
LIBRARIES = ("default.metallib", "ggml-tensor.metallib")
CASES = {f"prefill-{q}-{shape}" for q in ("q4_k", "q5_k", "q6_k")
         for shape in ("1024-256", "2051-303")} | {
    "prefill-q4_k-15360-17", "prefill-q4_k-3840-31", "prefill-q4_k-2048-41",
    "prefill-q6_k-3840-32", "prefill-q6_k-2048-17", "prefill-q6_k-2048-64",
    "prefill-q4_k-4096-61", "prefill-q4_k-3840-110", "prefill-q6_k-2048-127",
    "prefill-q4_k-15360-61", "prefill-q4_k-3840-33", "prefill-q4_k-15360-65",
    "prefill-q6_k-3840-61", "prefill-q6_k-3840-145",
    "prefill-q4_k-2048-512", "prefill-q6_k-2048-451",
    "prefill-q4_k-2048-327", "prefill-q4_k-2048-276",
    "prefill-q6_k-2048-513", "prefill-q6_k-2048-315",
    "prefill-q4_k-2048-49", "prefill-q6_k-2048-56",
    "prefill-q4_k-2048-259", "prefill-q6_k-2048-259",
    "prefill-q8_0-2048-769", "prefill-q8_0-4096-879", "prefill-q8_0-4096-513",
    # Dense IQ matrices by outputs and tokens. Only M1 Max shares their tiles.
    # Other GPUs log the same keys from the generic kernel.
    *(f"iq-prefill-{q}-{shape}" for q in ("iq1_s", "iq2_xxs", "iq2_xs", "iq2_s", "iq3_xxs", "iq3_s")
      for shape in ("2048-41", "2048-198", "2048-512", "8192-64")),
    "decode-q4_k-2048-1", "decode-q6_k-2048-1", "decode-q5_k-248320-1",
    "decode-q6_k-8192-1", "decode-q8_0-4096-1", "decode-q8_0-2048-1",
    # Dense IQ matrices by inputs and outputs. Only M1 Max runs their packed
    # kernels. Other GPUs log the same keys from the generic ones.
    "iq-decode-iq1_s-6656-19968", "iq-decode-iq2_xxs-19968-6656", "iq-decode-iq2_xs-4096-6656",
    "iq-decode-iq2_s-6656-4096", "iq-decode-iq3_xxs-6656-20032", "iq-decode-iq3_s-5120-17408",
    "iq-decode-iq3_s-17408-5120", "iq-decode-iq2_s-512-8192", "iq-decode-iq3_s-6656-256",
    "gemma-global-259", "gemma-local-259",
    "gemma-local-512-255", "gemma-local-448-256", "gemma-local-512-256",
    "gemma-residual-3836", "gemma-residual-3840", "gemma-residual-3844",
    "gemma-global-1", "gemma-local-1", "minicpm-1",
    "gemma-global-64", "gemma-global-67", "gemma-local-64", "gemma-local-67",
    "minicpm-64", "minicpm-67", "minicpm-packed-64", "minicpm-packed-67",
    "minicpm-259", "minicpm-packed-259",
    "swift-f16-129", "swift-q8-259", "swift-q8-direct-129",
    "minicpm-q8-1024-1", "minicpm-q8-3072-1", "minicpm-q8-4160-1",
    *(f"routed-mini-{name}-{n}" for name in ("up", "down", "q5-down", "q6-up", "q6-down", "q8-up", "q8-down")
      for n in (1, 31)),
    "routed-mini-up-59", "routed-mini-down-59", "routed-mini-up-129", "routed-mini-down-129",
    "routed-mini-q6-up-129", "routed-mini-q6-down-129",
    "routed-mini-up-512", "routed-mini-down-512",
    *(f"routed-swift-{name}-{n}" for name in ("iq2-s-up", "iq3-xxs-up", "iq3-s-down", "iq3-xxs-down")
      for n in (32, 127, 257, 512)),
    *(f"routed-swift-iq2-s-up-{n}" for n in (1, 2, 31, 128, 384, 385, 513)),
    "routed-mini-reduce-1", "routed-mini-reduce-59", "routed-mini-reduce-129",
    "attention-f16", "attention-q8_0", "attention-q4_0",
    *(f"routed-{q}-{n}" for q in ("iq2_s", "iq3_s", "iq3_xxs") for n in (1, 257)),
    "swift-512-decode-q5_k-2048-1",
    *(f"swift-{k}-{phase}-{q}-{m}-{n}" for k, q, m in (
        (2048, "q4_k", 12288), (2048, "q6_k", 8192), (4096, "q6_k", 2048), (256, "q6_k", 8192)
    ) for phase, n in (("decode", 1), ("prefill", 257))),
    "swift-hc-down", "swift-gdn-prepare", "table-iq4_nl",
}


def source_digest(root):
    manifest = {str(p.relative_to(root)): hashlib.sha256(p.read_bytes()).hexdigest()
                for p in root.rglob("*") if p.suffix in {".h", ".metal"}}
    if not {"ggml-common.h", "ggml-metal-impl.h", "kernels/mul_mm.metal"}.issubset(manifest):
        raise ValueError(f"Missing fallback Metal resources under {root}")
    return hashlib.sha256(json.dumps(manifest, sort_keys=True).encode()).hexdigest()


def compare(resources, source, compiled, malformed, *, stale=None):
    loader = f"ggml_metal_library_init: loading '{resources}/default.metallib'"
    recoveries = [("Recovery", malformed)]
    if stale is not None:
        if loader not in stale or "incompatible default.metallib" not in stale:
            raise ValueError("Previous library was not rejected as incompatible")
        recoveries.append(("Previous", stale))
    for mode, text in [("Source", source), *recoveries]:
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
    if len(flags) != 1 or any(flags != set(tensor.findall(text)) for _, text in [("Compiled", compiled), *recoveries]):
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
    for mode, text in [("Compiled", compiled), *recoveries]:
        actual = digests(text)
        different = sorted(key for key in CASES if expected[key] != actual[key])
        if different:
            raise ValueError(f"{mode} Metal output bytes changed for {different}")
    return {"tensor_api": "true" in flags, "digests": expected, "stale_recovered": stale is not None}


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
    parser.add_argument("--previous-library", type=Path,
                        help="Load a prior incompatible default.metallib in a fourth, isolated recovery pass")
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
        malformed = run("malformed")
        stale = None
        if args.previous_library:
            shutil.copyfile(args.previous_library, resources / "default.metallib")
            stale = run("previous")
        result = compare(resources, original, compiled, malformed, stale=stale)
        if args.previous_library:
            result["previous_library"] = hashlib.sha256((resources / "default.metallib").read_bytes()).hexdigest()
        result["libraries"] = hashes
        result["source_manifest"] = sources
        result["verified"] = True
        receipt.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
        modes = 4 if args.previous_library else 3
        print(f"{len(CASES)} matching result digests across {modes} modes. Tensor API active: {result['tensor_api']}.")


if __name__ == "__main__":
    main()
