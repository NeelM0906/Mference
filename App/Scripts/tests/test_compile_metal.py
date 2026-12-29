import re
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

SCRIPTS = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SCRIPTS))
import compile_metal


class MetalBundleTests(unittest.TestCase):
    def test_library_matches_the_backends_dispatch_list(self):
        source = SCRIPTS.parents[1] / "Sources/LlamaCpp/ggml/src/ggml-metal"
        default, tensor = compile_metal.plan(source)
        self.assertEqual(set(tensor), {"conv", "fa_tensor", "mul_mm_tensor"})
        self.assertIn("mul_mm", default)
        self.assertIn("conv", default)
        self.assertNotIn("fa_common", default)
        self.assertNotIn("fa_tensor", default)
        sources = {f.stem for f in (source / "kernels").glob("*.metal") if not f.stem.endswith("_common")}
        dispatch = (source / "ggml-metal-device.m").read_text().split("#define GGML_METAL_LIBS", 1)[1]
        library_names = set(re.findall(r"\bX\([A-Z0-9_]+,\s*([a-z0-9_]+)\)", dispatch.split("\n\n", 1)[0]))
        self.assertEqual(sources, library_names)
        self.assertEqual(set(default) | set(tensor), sources)
        self.assertEqual(len(set(default)), len(default))

    def test_verifier_requires_every_dense_codebook_kernel(self):
        kernels = SCRIPTS.parents[1] / "Sources/LlamaCpp/ggml/src/ggml-metal/kernels"
        required = set(re.findall(r'"(kernel_\w+)"', (SCRIPTS / "VerifyMetalLibrary.swift").read_text()))
        for name, entry, count in [
            ("mul_mm.metal", r"kernel_mul_mm_(?:wide|short|short_8)_iq\w+", 18),
            ("mul_mv.metal", r"kernel_mul_mv_iq\w+_f32_packed", 6),
        ]:
            exported = set(re.findall(rf'host_name\("({entry})"\)', (kernels / name).read_text()))
            with self.subTest(name=name):
                self.assertEqual(len(exported), count)
                self.assertEqual(exported - required, set())

    def test_architecture_variants_and_source_fallback(self):
        with TemporaryDirectory() as temp:
            calls = []
            resources = self.fixture(Path(temp))
            def compiler(command, **kwargs):
                calls.append(command)
                Path(command[-1]).write_bytes(b"MTLB-fixture")
            compile_metal.build(resources, Path(temp), runner=compiler)
            self.assertEqual({f.name for f in resources.glob("*.metallib")},
                             {"ggml-tensor.metallib", "default.metallib"})
            self.assertTrue((resources / "kernels/mul_mm.metal").is_file())
            for command in calls:
                if "-c" not in command:
                    continue
                self.assertIn("-DGGML_METAL_HAS_BF16=1", command)
                self.assertIn("air64-apple-macos26.0", command)
                self.assertEqual("-DGGML_METAL_HAS_TENSOR=1" in command,
                                 "/tensor/" in str(command[-1]))

    def test_tensor_link_failure_does_not_package_incomplete_libraries(self):
        with TemporaryDirectory() as temp:
            resources = self.fixture(Path(temp))
            def broken(command, **kwargs):
                if Path(command[-1]).name == "ggml-tensor.metallib":
                    raise subprocess.CalledProcessError(1, command)
                Path(command[-1]).write_bytes(b"MTLB-fixture")
            with self.assertRaises(subprocess.CalledProcessError):
                compile_metal.build(resources, Path(temp), runner=broken)
            self.assertEqual(list(resources.glob("*.metallib")), [])

    def test_missing_header_refuses_stale_resources(self):
        with TemporaryDirectory() as temp:
            resources = self.fixture(Path(temp))
            (resources / "ggml-common.h").unlink()
            with self.assertRaises(FileNotFoundError):
                compile_metal.build(resources, Path(temp), runner=self.fail)

    def fixture(self, root):
        for name in ("metal", "metallib"):
            (root / name).touch()
        resources = root / "resources"
        kernels = resources / "kernels"
        kernels.mkdir(parents=True)
        for name in ("ggml-common.h", "ggml-metal-impl.h"):
            (resources / name).touch()
        for name in ("conv", "fa_tensor", "mul_mm_tensor", "mul_mm", "norm", "fa_common"):
            (kernels / (name + ".metal")).touch()
        return resources
