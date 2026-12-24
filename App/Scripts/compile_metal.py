#!/usr/bin/env python3
"""Precompile the exact GGML resources staged inside a Mac app before signing."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import os
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory


def plan(resources):
    # *_common.metal files are includes. The Metal 4 tensor library replaces
    # select functions only on GPUs that ggml identifies as tensor-capable.
    names = sorted(p.stem for p in (resources / "kernels").glob("*.metal")
                   if not p.stem.endswith("_common"))
    tensor = ["conv", "fa_tensor", "mul_mm_tensor"]
    if not {"conv", "fa_tensor", "mul_mm", "mul_mm_tensor"}.issubset(names):
        raise FileNotFoundError("Incomplete ggml-metal kernel resources")
    return [name for name in names if not name.endswith("_tensor")], tensor


def build(resources, tools, runner=subprocess.run):
    default, tensor = plan(resources)
    for path in [resources / "ggml-common.h", resources / "ggml-metal-impl.h",
                 tools / "metal", tools / "metallib"]:
        if not path.is_file():
            raise FileNotFoundError(path)
    # Keep the original source files. A developer build can omit this step
    # entirely and the engine will compile from the same files at runtime.
    with TemporaryDirectory(prefix=".compile-", dir=resources) as tmp:
        staging = Path(tmp)
        variants = [("default", default, "default.metallib"), ("tensor", tensor, "ggml-tensor.metallib")]
        for variant, names, _ in variants:
            (staging / variant).mkdir()

        def compile_one(pair):
            variant, name = pair
            source = resources / "kernels" / (name + ".metal")
            air = staging / variant / (name + ".air")
            command = [str(tools / "metal"), "-target", "air64-apple-macos26.0",
                       "-std=metal4.0", "-I", str(resources), "-DGGML_METAL_HAS_BF16=1"]
            if variant == "tensor":
                command.append("-DGGML_METAL_HAS_TENSOR=1")
            runner(command + ["-c", str(source), "-o", str(air)], check=True)

        with ThreadPoolExecutor(max_workers=4) as pool:
            list(pool.map(compile_one, [(v, n) for v, names, _ in variants for n in names]))
        for variant, names, target in variants:
            modules = [str(staging / variant / (name + ".air")) for name in names]
            path = staging / target
            runner([str(tools / "metallib"), *modules, "-o", str(path)], check=True)
            with path.open("rb") as f:
                if f.read(4) != b"MTLB":
                    raise RuntimeError(f"Metal compiler did not produce a library at {path}")
        for _, _, name in variants:
            (staging / name).replace(resources / name)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("resources", type=Path, help="Mference_LlamaCpp.bundle/Contents/Resources")
    parser.add_argument("--tools", type=Path, required=True, help="Apple Metal toolchain usr/bin directory")
    args = parser.parse_args()
    os.environ["SDKROOT"] = subprocess.check_output(
        ["xcrun", "--sdk", "macosx", "--show-sdk-path"], text=True).strip()
    build(args.resources.resolve(strict=True), args.tools.resolve(strict=True))
