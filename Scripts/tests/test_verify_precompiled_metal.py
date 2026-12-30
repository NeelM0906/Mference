from pathlib import Path
import re
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import verify_precompiled_metal as metal


class MetalParityTests(unittest.TestCase):
    root = Path("/test/Resources")

    def setUp(self):
        results = "".join(f"MF_METAL_RESULT {key} {'a' * 64}\n" for key in metal.CASES)
        device = "ggml_metal_device_init: has tensor            = false\n"
        self.source = (
            f"ggml_metal_library_init: loading '{self.root}/kernels/mul_mm.metal'\n"
            "ggml_metal_library_compile_all: loaded 37 libraries from source in 3 sec\n"
        ) + device + results
        self.binary = (
            f"ggml_metal_library_init: loading '{self.root}/default.metallib'\n"
            "ggml_metal_library_init: loaded in 0.01 sec\n"
        ) + device + results
        self.malformed = (
            f"ggml_metal_library_init: loading '{self.root}/default.metallib'\n"
            "ggml_metal_library_init: could not load default.metallib, loading kernel sources\n"
        ) + self.source

    def test_requires_matching_results_and_loader_evidence(self):
        result = metal.compare(self.root, self.source, self.binary, self.malformed)
        self.assertEqual(set(result["digests"]), metal.CASES)
        self.assertFalse(result["tensor_api"])
        for invalid in (self.binary.replace("/test/", "/elsewhere/"),
                        self.binary + "ggml_metal_library_compile_all: compiled 'fa_f16' library\n",
                        self.binary.replace("a" * 64, "b" * 64, 1),
                        self.binary.replace("MF_METAL_RESULT", "missing", 1),
                        self.binary + self.binary):
            with self.subTest(invalid=invalid[:72]), self.assertRaises(ValueError):
                metal.compare(self.root, self.source, invalid, self.malformed)
        with self.assertRaises(ValueError):
            metal.compare(self.root, self.binary, self.binary, self.malformed)

    def test_invalid_binary_requires_a_real_load_failure_and_equivalent_recovery(self):
        for invalid in (self.source, self.binary,
                        self.malformed.replace("/test/", "/elsewhere/"),
                        self.malformed.replace("a" * 64, "b" * 64, 1),
                        self.malformed.replace("ggml_metal_library_compile_all:", "missing")):
            with self.subTest(invalid=invalid[:72]), self.assertRaises(ValueError):
                metal.compare(self.root, self.source, self.binary, invalid)

    def test_previous_binary_requires_compatibility_rejection_and_matching_recovery(self):
        stale = self.malformed.replace("could not load", "incompatible")
        result = metal.compare(self.root, self.source, self.binary, self.malformed, stale=stale)
        self.assertTrue(result["stale_recovered"])
        for wrong in (self.binary, self.source, self.malformed,
                      stale.replace("a" * 64, "b" * 64, 1),
                      stale.replace("ggml_metal_library_compile_all:", "missing"),
                      stale.replace("= false", "= true")):
            with self.assertRaises(ValueError):
                metal.compare(self.root, self.source, self.binary, self.malformed, stale=wrong)

    def test_prefill_fixtures_match_the_swift_suite(self):
        suite = (metal.ROOT / "Tests/LlamaCpp/IQPrefillTests.swift").read_text()
        formats = re.search(r"static let formats = \[(.+?)\]", suite, re.DOTALL)[1]
        logged = {f"iq-prefill-{q.lower()}-{int(rows)}-{tokens}" for q in re.findall(r"GGML_TYPE_(IQ\w+)", formats)
                  for rows, rule in re.findall(r"compare\(type, [\d_]+, ([\d_]+), tokens, log: (.+)\)", suite)
                  for tokens in re.findall(r"tokens == (\d+)", rule)}
        self.assertEqual({key for key in metal.CASES if key.startswith("iq-prefill-")}, logged)
        self.assertRegex("IQPrefillTests", f"^(?:{metal.FILTER})$")

    def test_decode_fixtures_match_the_swift_suite(self):
        # A shape added to the suite must also be compared between libraries.
        suite = (metal.ROOT / "Tests/LlamaCpp/IQDecodeTests.swift").read_text()
        shapes = re.findall(r"\(GGML_TYPE_(IQ\w+), ([\d_]+), ([\d_]+)\)", suite)
        logged = {f"iq-decode-{q.lower()}-{int(k)}-{int(rows)}" for q, k, rows in shapes}
        self.assertEqual({key for key in metal.CASES if key.startswith("iq-decode-")}, logged)
        self.assertRegex("IQDecodeTests", f"^(?:{metal.FILTER})$")

    def test_package_must_retain_the_same_fallback_sources(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            with self.assertRaises(ValueError):
                metal.source_digest(root)
            (root / "kernels").mkdir()
            for path in ("ggml-common.h", "ggml-metal-impl.h", "kernels/mul_mm.metal"):
                (root / path).write_text("original")
            digest = metal.source_digest(root)
            (root / "default.metallib").write_bytes(b"MTLB")
            self.assertEqual(metal.source_digest(root), digest)
            (root / "ggml-common.h").write_text("changed")
            self.assertNotEqual(metal.source_digest(root), digest)

    def test_tensor_device_must_load_matching_second_library(self):
        source = self.source.replace("false", "true")
        compiled = self.binary.replace("false", "true")
        malformed = self.malformed.replace("false", "true")
        with self.assertRaises(ValueError):
            metal.compare(self.root, source, self.binary, malformed)
        with self.assertRaises(ValueError):
            metal.compare(self.root, source, compiled, malformed)
        compiled += f"ggml_metal_library_init: loaded '{self.root}/ggml-tensor.metallib'\n"
        self.assertTrue(metal.compare(self.root, source, compiled, malformed)["tensor_api"])
