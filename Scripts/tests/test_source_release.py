import hashlib
import io
import json
from pathlib import Path
import subprocess
import sys
import tarfile
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from check_source_archive import validate_archive
from package_source_release import package


BUNDLE_FILES = [
    "App/Scripts/check-no-ui-harness.sh", "App/Scripts/searxng/stage_python.py",
    "OPEN_SOURCE_LICENSES.md", "Vendor/swift-jinja/LICENSE",
    "App/Resources/SearXNG/settings.yml", "Vendor/swift-jinja/Tests/JinjaTests/probe.swift",
    "Sources/LlamaCpp/vendoring/LICENSE-llama.cpp", "Sources/LlamaCpp/vendoring/LICENSE-nlohmann-json",
    "App/Resources/Info.plist", "App/Resources/AppIcon.icns", "App/Resources/Mference.entitlements",
    "App/Resources/Scenery/Moonrise.png", "App/Resources/Scenery/Morning.png", "App/Resources/Fonts/OFL.txt",
    "App/Resources/SearXNG/OPEN_SOURCE_LICENSES.md", "App/Resources/SearXNG/SOURCES.md",
    "App/Scripts/OfflineInstaller/Gemma.txt", "App/Scripts/OfflineInstaller/Package.swift",
    "App/Scripts/OfflineInstaller/Sources/MferenceInstaller/Installer.swift",
    "App/Scripts/OfflineInstaller/Sources/MferenceInstaller/InstallerApp.swift",
    "App/Scripts/OfflineInstaller/ImageTests/OfflineImageInstallTests.swift",
]


class SourceReleaseTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name) / "repo"
        self.root.mkdir()
        self.git("init", "-q")
        self.git("config", "user.email", "release-test@example.invalid")
        self.git("config", "user.name", "Source Release Test")
        vendor = "Sources/LlamaCpp/vendoring/"
        kernel = "ggml/src/ggml-metal/kernels/add.metal"
        for name in ["Package.swift", "Package.resolved", "LICENSE", "LICENSE-APACHE", "LICENSE-GGML",
                     "README.md", "Scripts/test.sh", "Scripts/check_engine_source.py", "Scripts/verify_precompiled_metal.py",
                     "Vendor/swift-jinja/Package.swift", "Vendor/swift-jinja/Sources/Jinja/probe.swift",
                     "Scripts/gguf_pair.py", "Scripts/tests/test_gguf_pair.py",
                     "Scripts/stage_gguf.py", "Scripts/tests/test_stage_gguf.py",
                     "App/Scripts/compile_metal.py", "App/Scripts/VerifyMetalLibrary.swift",
                     *BUNDLE_FILES, "App/Scripts/offline_installer.py", "Tests/LlamaCpp/SwiftQwenProjectionTests.swift",
                     "App/Scripts/searxng/prepare.sh", "App/Scripts/searxng/pins.env", "App/Scripts/searxng/wheels.lock",
                     "Scripts/server_stream_bench.py", "Tests/LlamaCpp/MiniCPMProjectionTests.swift",
                     "Tests/LlamaCpp/GemmaResidualTests.swift", "Tests/LlamaCpp/MiniCPMReductionTests.swift",
                     "Sources/MferenceEngine/LlamaSampler.swift", "Tests/MferenceEngine/LlamaSelectionTests.swift",
                     "Tests/LlamaCpp/GemmaAttentionTests.swift", "docs/GGUF_BENCHMARKS.md",
                     "docs/benchmark-prompts/everyday-v1/mail.json",
                     "docs/benchmark-prompts/everyday-v1/meeting.json", "docs/benchmark-prompts/everyday-v1/files.json",
                     "docs/benchmark-prompts/real-generation-v1/short-explanation.json", "docs/benchmark-prompts/real-generation-v1/long-synthesis.json",
                     "docs/benchmark-prompts/tool-turns-v1/cases.json",
                     "App/Package.swift", "App/Package.resolved", "App/Sources/MferenceMac/main.swift",
                     "App/Scripts/bundle.sh", "Sources/MferenceEngine/ProductWeights.swift",
                     "Sources/MferenceEngine/LlamaBackend.swift", "Tests/LlamaCpp/PrefillTileTests.swift",
                     vendor + "vendor.sh", vendor + "UPSTREAM.sha256", vendor + "patches.txt", vendor + "probe.patch",
                     "Sources/LlamaCpp/ggml/src/ggml-common.h",
                     "Sources/LlamaCpp/ggml/src/ggml-metal/ggml-metal-impl.h",
                     "Sources/LlamaCpp/ggml/src/ggml-metal/kernels/mul_mm.metal",
                     "Sources/LlamaCpp/" + kernel, "Sources/LlamaCpp/include/module.modulemap",
                     "Sources/LlamaCpp/include/mference_mtp.h", "Sources/LlamaCpp/shim/mference_mtp.cpp",
                     "Sources/LlamaCpp/shim/mference_prefix.cpp", "Sources/LlamaCpp/shim/mference_qsa.h",
                     "Sources/LlamaCpp/shim/mference_pager.h",
                     "Sources/Mference/probe.swift", "Sources/MferenceServer/probe.swift", "Tests/probe.swift"]:
            path = self.root / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text("probe.patch\n" if name == vendor + "patches.txt" else "test fixture\n")
            if name.endswith(".sh"):
                path.chmod(0o755)
        (self.root / vendor / "UPSTREAM.sha256").write_text(
            f"# llama.cpp {'f' * 40}, vendored by vendoring/vendor.sh.\n{'a' * 64}  {kernel}  {kernel}\n")
        self.git("add", ".")
        self.git("commit", "-qm", "source fixture")

    def git(self, *args):
        return subprocess.run(["git", "-C", str(self.root), *args], check=True, capture_output=True).stdout

    def output(self, name="out"):
        return Path(self.temporary.name) / name

    def test_reproducible_checksums_provenance_and_modes(self):
        first = package(self.root, self.output(), "0.1.0-rc.1")
        self.git("config", "tar.umask", "0077")
        second = package(self.root, self.output("again"), "0.1.0-rc.1")
        for a, b in zip(first["files"], second["files"]):
            self.assertEqual(Path(a).read_bytes(), Path(b).read_bytes())
        archive, manifest, checksums = map(Path, first["files"])
        metadata = json.loads(manifest.read_text())
        self.assertEqual(metadata["commit"], self.git("rev-parse", "HEAD").decode().strip())
        self.assertEqual(metadata["archive"]["sha256"], hashlib.sha256(archive.read_bytes()).hexdigest())
        for line in checksums.read_text().splitlines():
            digest, name = line.split("  ")
            self.assertEqual(digest, hashlib.sha256((self.output() / name).read_bytes()).hexdigest())
        with tarfile.open(archive) as tar:
            self.assertEqual(metadata["archive_entries"], len(tar.getmembers()))
            self.assertEqual(metadata["source_entries"] + 1, metadata["archive_entries"])
            self.assertTrue(tar.getmember("mference-0.1.0-rc.1/Scripts/test.sh").mode & 0o111)
            self.assertTrue(all(m.name.startswith("mference-0.1.0-rc.1") for m in tar.getmembers()))

    def test_untracked_models_and_secrets_never_enter_archive(self):
        (self.root / ".env").write_text("NOT_A_REAL_SECRET=test\n")
        (self.root / "scratch").mkdir()
        (self.root / "scratch/model.gturbo").write_text("not weights\n")
        result = package(self.root, self.output(), "0.1.0")
        with tarfile.open(result["files"][0]) as tar:
            self.assertIn("mference-0.1.0/App/Scripts/searxng/pins.env", tar.getnames())
            self.assertFalse(any(part == "scratch" or part == ".env" or part.startswith(".env.")
                                 for name in tar.getnames() for part in Path(name).parts))

    def test_dirty_tracked_and_overwrite_rejected(self):
        package(self.root, self.output(), "0.1.0")
        with self.assertRaisesRegex(ValueError, "overwrite"):
            package(self.root, self.output(), "0.1.0")
        (self.root / "README.md").write_text("changed\n")
        with self.assertRaisesRegex(ValueError, "commit tracked"):
            package(self.root, self.output("dirty"), "0.1.0")

    def test_invalid_version_rejected(self):
        for version in ["../escape", "v1", "1.02.3", "1.2.3-rc.01", "$(command)", "1.2.3/else"]:
            with self.subTest(version=version), self.assertRaises(ValueError):
                package(self.root, self.output(), version)

    def test_missing_file_and_executable_bit_rejected(self):
        (self.root / "Scripts/test.sh").chmod(0o644)
        self.git("add", ".")
        self.git("commit", "-qm", "lose execute bit")
        with self.assertRaisesRegex(ValueError, "executable"):
            package(self.root, self.output(), "0.1.0")
        self.git("rm", "LICENSE")
        self.git("commit", "-qm", "missing license")
        with self.assertRaisesRegex(ValueError, "missing.*LICENSE"):
            package(self.root, self.output(), "0.1.0")

    def test_unsafe_archive_members_rejected(self):
        raw = self.git("archive", "--format=tar", "HEAD")
        for name, kind in [("../escape", tarfile.REGTYPE), (".env.production", tarfile.REGTYPE),
                           ("scratch/model.gturbo/manifest.json", tarfile.REGTYPE),
                           ("extra/model.gguf", tarfile.REGTYPE), ("App/build/Mference.app/Contents/Info.plist", tarfile.REGTYPE),
                           ("dirty/default.metallib", tarfile.REGTYPE),
                           ("link", tarfile.SYMTYPE), ("fifo", tarfile.FIFOTYPE),
                           ("README.md", tarfile.REGTYPE)]:
            output = io.BytesIO()
            with tarfile.open(fileobj=io.BytesIO(raw)) as source, tarfile.open(fileobj=output, mode="w") as dest:
                for member in source.getmembers():
                    dest.addfile(member, source.extractfile(member) if member.isfile() else None)
                member = tarfile.TarInfo(name)
                member.type = kind
                member.linkname = "../../outside" if kind == tarfile.SYMTYPE else ""
                dest.addfile(member)
            with self.subTest(name=name), self.assertRaises(ValueError):
                validate_archive(output.getvalue())

    def test_shared_engine_and_app_are_required_in_the_distributed_archive(self):
        raw = self.git("archive", "--format=tar", "HEAD")
        for name in ["App/Package.resolved", "App/Sources/MferenceMac/main.swift", "Scripts/check_engine_source.py",
                     "Scripts/gguf_pair.py", "docs/GGUF_BENCHMARKS.md",
                     "docs/benchmark-prompts/everyday-v1/meeting.json", "docs/benchmark-prompts/tool-turns-v1/cases.json",
                     "Scripts/stage_gguf.py", "Scripts/tests/test_stage_gguf.py",
                     "App/Scripts/compile_metal.py", "App/Scripts/VerifyMetalLibrary.swift",
                     *BUNDLE_FILES, "App/Scripts/offline_installer.py", "Tests/LlamaCpp/SwiftQwenProjectionTests.swift",
                     "App/Scripts/searxng/prepare.sh", "App/Scripts/searxng/pins.env", "App/Scripts/searxng/wheels.lock",
                     "Vendor/swift-jinja/Sources/Jinja/probe.swift", "Sources/MferenceEngine/LlamaBackend.swift",
                     "Sources/LlamaCpp/ggml/src/ggml-metal/kernels/mul_mm.metal",
                     "Sources/LlamaCpp/ggml/src/ggml-metal/kernels/add.metal", "Sources/LlamaCpp/shim/mference_qsa.h",
                     "Tests/LlamaCpp/GemmaResidualTests.swift", "Tests/LlamaCpp/MiniCPMReductionTests.swift",
                     "Sources/MferenceEngine/LlamaSampler.swift", "Tests/MferenceEngine/LlamaSelectionTests.swift",
                     "Sources/LlamaCpp/vendoring/probe.patch", "Tests/LlamaCpp/PrefillTileTests.swift"]:
            output = io.BytesIO()
            with tarfile.open(fileobj=io.BytesIO(raw)) as source, tarfile.open(fileobj=output, mode="w") as dest:
                for member in source.getmembers():
                    if member.name != name:
                        dest.addfile(member, source.extractfile(member) if member.isfile() else None)
            with self.subTest(name=name), self.assertRaisesRegex(ValueError, "missing"):
                validate_archive(output.getvalue())


if __name__ == "__main__":
    unittest.main()
