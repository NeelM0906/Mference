import contextlib
import hashlib
import io
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import stage_gguf as stage


RESOURCES = Path("Mference_LlamaCpp.bundle/Contents/Resources")
LIBRARIES = ("default.metallib", "ggml-tensor.metallib")


class StageTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name).resolve()
        self.products = self.root / "Build Products"
        self.out = self.root / "control"
        self.resources = self.products / RESOURCES
        (self.resources / "kernels").mkdir(parents=True)
        self.server = self.products / "MferenceServer"
        self.server.write_bytes(b"fixture only")
        self.server.chmod(0o755)
        for name in ("ggml-common.h", "ggml-metal-impl.h", "kernels/common.h",
                     "kernels/mul_mm.metal", "kernels/conv.metal", "kernels/fa_tensor.metal",
                     "kernels/mul_mm_tensor.metal", "kernels/mul_mv.metal", "kernels/norm.metal"):
            (self.resources / name).write_text(name)
        self.donor = self.root / "App.app/Contents/Resources"
        shutil.copytree(self.resources, self.donor / RESOURCES)
        self.libraries(self.donor / RESOURCES)
        for name in ("runtime", "swift-crypto_Crypto", "AppTestsData", "VerifierTest"):
            folder = self.products / (name + ".bundle")
            folder.mkdir()
            (folder / "item").write_text(name)
        run = patch.object(stage.subprocess, "run")
        self.run_tool = run.start()
        self.addCleanup(run.stop)

    def libraries(self, folder):
        for name in LIBRARIES:
            (folder / name).write_bytes(b"MTLB" + name.encode())

    def cli(self, *args):
        argv = ("--products", self.products, "--out", self.out, *args)
        with contextlib.redirect_stdout(io.StringIO()):
            stage.main(list(map(str, argv)))

    def reject(self, *args):
        with contextlib.redirect_stderr(io.StringIO()) as err, self.assertRaises(SystemExit):
            self.cli(*args)
        self.assertIn("error", err.getvalue().lower())
        self.assertFalse(os.path.lexists(self.out))

    def test_source_only_accepts_swiftpm_release_alias_and_skips_test_assets(self):
        release = self.root / ".build/release"
        release.parent.mkdir()
        release.symlink_to(self.products, target_is_directory=True)
        with patch.object(stage, "ROOT", self.root), contextlib.redirect_stdout(io.StringIO()):
            stage.main(["--out", str(self.out), "--source-only"])
        self.run_tool.assert_not_called()
        self.assertTrue(os.access(self.out / "MferenceServer", os.X_OK))
        self.assertEqual((self.out / "runtime.bundle/item").read_text(), "runtime")
        self.assertFalse((self.out / "AppTestsData.bundle").exists())
        self.assertFalse((self.out / "VerifierTest.bundle").exists())
        self.assertFalse(list(self.out.rglob("*.metallib")))
        pins = json.loads((self.out / "staged.json").read_text())
        for name in ("MferenceServer", str(RESOURCES / "kernels/norm.metal")):
            self.assertEqual(pins[name], hashlib.sha256((self.out / name).read_bytes()).hexdigest())

    def test_compile_and_verify_only_the_copy(self):
        tools = self.root / "Metal Tools"
        verifier = self.root / "earlier.swift"
        verifier.write_text("// explicit trusted verifier")
        def invoke(argv, *, check):
            self.assertTrue(check)
            if "compile_metal.py" in " ".join(argv):
                self.assertIn(str(tools), argv)
                self.assertIn(str(self.out / RESOURCES), argv)
                self.libraries(self.out / RESOURCES)
            else:
                self.assertEqual(argv, ["xcrun", "swift", str(verifier), str(self.out / RESOURCES)])
        self.run_tool.side_effect = invoke
        self.cli("--metal-tools", tools, "--verifier", verifier)
        self.assertEqual(self.run_tool.call_count, 2)
        self.assertFalse(list(self.products.rglob("*.metallib")))

    def test_reuse_direct_and_app_resources_is_verified(self):
        for i, donor in enumerate((self.donor, self.donor / RESOURCES)):
            self.out = self.root / f"copy-{i}"
            self.cli("--compiled-resources", donor)
            self.run_tool.assert_called_once_with(
                ["xcrun", "swift", str(stage.ROOT / "App/Scripts/VerifyMetalLibrary.swift"),
                 str(self.out / RESOURCES)], check=True)
            self.run_tool.reset_mock()
            pins = json.loads((self.out / "staged.json").read_text())
            for name in LIBRARIES:
                path = RESOURCES / name
                self.assertEqual(pins[str(path)], hashlib.sha256((self.donor / path).read_bytes()).hexdigest())

    def test_rejects_change_extra_or_missing_sources_and_bad_libraries(self):
        donor = self.donor / RESOURCES
        for name, data in (("kernels/norm.metal", b"changed"), ("kernels/extra.h", b"x"),
                           ("kernels/norm.metal", None), ("ggml-common.h", b"bad"),
                           (LIBRARIES[0], None), (LIBRARIES[1], b"wrong")):
            file = donor / name
            before = file.read_bytes() if file.exists() else None
            if data is None:
                file.unlink()
            else:
                file.write_bytes(data)
            self.reject("--compiled-resources", donor)
            if before is None:
                file.unlink()
            else:
                file.write_bytes(before)
        self.run_tool.assert_not_called()

    def test_compiler_must_leave_complete_unchanged_sources_and_two_libraries(self):
        def replace_source(argv, *, check):
            self.libraries(self.out / RESOURCES)
            (self.out / RESOURCES / "ggml-common.h").write_text("different")
        self.reject("--metal-tools", self.root)
        self.run_tool.side_effect = replace_source
        self.reject("--metal-tools", self.root)
        self.assertEqual(self.run_tool.call_count, 2)
        self.assertEqual((self.resources / "ggml-common.h").read_text(), "ggml-common.h")

    def test_no_implicit_mode_or_mixed_sources(self):
        self.reject()
        self.reject("--compiled-resources", self.donor, "--source-only")
        self.reject("--source-only", "--verifier", "unused.swift")
        (self.resources / LIBRARIES[0]).write_bytes(b"MTLBstale")
        self.reject("--source-only")
        self.run_tool.assert_not_called()

    def test_rejects_missing_server_incomplete_fallback_and_bad_bundle_layout(self):
        self.server.rename(self.root / "parked")
        self.reject("--source-only")
        (self.root / "parked").rename(self.server)
        self.server.chmod(0o644)
        self.reject("--source-only")
        self.server.chmod(0o755)
        (self.resources / "kernels/norm.metal").unlink()
        self.reject("--source-only")
        (self.resources / "kernels/norm.metal").touch()
        (self.resources / "ggml-common.h").unlink()
        self.reject("--source-only")
        self.resources.rename(self.resources.with_name("Other"))
        self.reject("--source-only")

    def test_rejects_donor_bundle_link_even_with_inner_path_and_keeps_app_read_only(self):
        original = self.donor / RESOURCES.parts[0]
        moved = self.root / "moved.bundle"
        original.rename(moved)
        original.symlink_to(moved, target_is_directory=True)
        self.reject("--compiled-resources", self.donor / RESOURCES)
        original.unlink()
        moved.rename(original)
        self.out = self.donor / "not-an-output"
        for donor in (self.donor, self.donor / RESOURCES):
            self.reject("--compiled-resources", donor)
        self.run_tool.assert_not_called()

    def test_rejects_links_and_special_files_without_entering_them(self):
        self.server.rename(self.root / "target")
        self.server.symlink_to(self.root / "target")
        self.reject("--source-only")
        self.server.unlink()
        (self.root / "target").rename(self.server)
        for path in (self.products / "external.bundle", self.resources / "kernels/ref.metal",
                     self.donor / RESOURCES / "injected.h", self.donor / RESOURCES / "kernels/link"):
            path.symlink_to(self.root)
            self.reject("--compiled-resources", self.donor)
            path.unlink()
        alias = self.root / "alias"
        alias.symlink_to(self.donor, target_is_directory=True)
        self.reject("--compiled-resources", alias)
        os.mkfifo(self.products / "runtime.bundle/not-a-file")
        self.reject("--source-only")
        self.run_tool.assert_not_called()

    def test_never_overwrites_an_output_or_writes_into_inputs(self):
        self.out.mkdir()
        with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            self.cli("--source-only")
        self.assertEqual(list(self.out.iterdir()), [])
        self.out = self.root / "dangling"
        self.out.symlink_to(self.root / "missing")
        with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            self.cli("--source-only")
        self.assertTrue(self.out.is_symlink())
        self.out = self.resources / "nested"
        self.reject("--source-only")

    def test_failed_verification_leaves_no_output_and_never_downgrades(self):
        self.run_tool.side_effect = subprocess.CalledProcessError(1, "verifier")
        self.reject("--compiled-resources", self.donor)
        self.assertTrue((self.donor / RESOURCES / LIBRARIES[1]).is_file())
        self.assertFalse(list(self.products.rglob("*.metallib")))
