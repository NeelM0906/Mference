"""Model-free checks on the same llama.cpp tree SwiftPM compiles."""
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest

SCRIPTS = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SCRIPTS))
import check_engine_source as engine
from verify_precompiled_metal import source_digest


class EngineSourceTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.parent = Path(temp.name) / "source without git"
        self.target = shutil.copytree(SCRIPTS.parent / "Sources/LlamaCpp", self.parent / "Sources/LlamaCpp")
        self.vendor = self.target / "vendoring"
        self.patches = self.vendor / "patches.txt"

    def test_source_only_run_matches_packaged_metal_manifest_and_does_not_change_files(self):
        def snapshot():
            return {p: hashlib.sha256(p.read_bytes()).digest()
                    for p in self.target.rglob("*") if p.is_file()}

        before = snapshot()
        receipt = engine.verify(self.target)
        self.assertEqual(before, snapshot())
        # Run from a different directory in a tree without a Git repository.
        scripts = self.parent / "Scripts"
        scripts.mkdir()
        for name in ["check_engine_source.py", "verify_precompiled_metal.py"]:
            shutil.copyfile(SCRIPTS / name, scripts / name)
        out = subprocess.check_output([sys.executable, "-B", scripts / "check_engine_source.py"],
                                      cwd=self.parent.parent)
        self.assertEqual(json.loads(out), receipt)
        self.assertNotIn(str(self.parent), out.decode())
        self.assertIn(receipt["upstream_commit"], (self.vendor / "UPSTREAM.sha256").read_text().splitlines()[0])
        self.assertGreaterEqual(receipt["upstream_files"], 500)
        self.assertEqual([patch["name"] for patch in receipt["patches"]], self.patches.read_text().splitlines())
        self.assertIn("prefill-staging.patch", self.patches.read_text().splitlines())

        # Use the layout SwiftPM creates for the fallback files in the app.
        ggml = self.target / "ggml/src"
        metallib = ggml / "ggml-metal"
        resources = self.parent / "Resources"
        shutil.copytree(metallib / "kernels", resources / "kernels")
        shutil.copyfile(ggml / "ggml-common.h", resources / "ggml-common.h")
        shutil.copyfile(metallib / "ggml-metal-impl.h", resources / "ggml-metal-impl.h")
        self.assertEqual(receipt["source_manifest"], source_digest(resources))

    def test_unrecorded_changes_to_patched_and_unpatched_files_fail(self):
        for name in ["ggml/src/ggml-metal/kernels/mul_mm.metal", "src/llama-version.h"]:
            path = self.target / name
            original = path.read_bytes()
            path.write_bytes(original + b"// undeclared edit\n")
            with self.subTest(name=name), self.assertRaisesRegex(ValueError, path.name):
                engine.verify(self.target)
            self.assertEqual(path.read_bytes(), original + b"// undeclared edit\n")
            path.write_bytes(original)

    def test_extra_or_missing_source_rejected(self):
        path = self.target / "extra.cpp"
        path.write_text("extra")
        with self.assertRaisesRegex(ValueError, "extra.cpp"):
            engine.verify(self.target)
        path.unlink()
        (self.target / "ggml/src/ggml-metal/kernels/mul_mm.metal").unlink()
        with self.assertRaisesRegex(ValueError, "mul_mm.metal"):
            engine.verify(self.target)

    def test_bad_series_and_missing_patch_rejected(self):
        lines = self.patches.read_text().splitlines()
        for invalid in [[], lines[1:], lines + lines[:1], lines + ["../elsewhere.patch"]]:
            self.patches.write_text("\n".join(invalid) + "\n")
            with self.subTest(lines=len(invalid)), self.assertRaisesRegex(ValueError, "patch"):
                engine.verify(self.target)
        self.patches.write_text("\n".join(lines) + "\n")
        (self.vendor / lines[0]).unlink()
        with self.assertRaisesRegex(ValueError, lines[0]):
            engine.verify(self.target)

    def test_declared_patch_must_apply_and_the_manifest_must_be_unambiguous(self):
        manifest = self.vendor / "UPSTREAM.sha256"
        original = manifest.read_text()
        manifest.write_text(original + original.splitlines()[-1] + "\n")
        with self.assertRaisesRegex(ValueError, "duplicate"):
            engine.verify(self.target)
        manifest.write_text(original)
        (self.vendor / "prefill.patch").write_text("invalid hunk\n")
        with self.assertRaisesRegex(ValueError, "prefill.patch"):
            engine.verify(self.target)

    def test_wrong_pin_or_external_source_rejected(self):
        manifest = self.vendor / "UPSTREAM.sha256"
        saved = manifest.read_text()
        manifest.write_text(saved.replace(saved.split()[2].strip(","), "f" * 40))
        with self.assertRaisesRegex(ValueError, "pin"):
            engine.verify(self.target)
        manifest.write_text(saved)
        common = self.target / "ggml/src/ggml-common.h"
        other = self.parent / "other"
        common.rename(other)
        common.symlink_to(other)
        with self.assertRaisesRegex(ValueError, "ggml-common.h"):
            engine.verify(self.target)


if __name__ == "__main__":
    unittest.main()
