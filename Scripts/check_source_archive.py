#!/usr/bin/env python3
"""Check the distributable tracked source, without extracting or downloading."""
import io
from pathlib import PurePosixPath
import subprocess
import tarfile

from check_engine_source import LOCAL, patch_series, sources


def validate_archive(archive):
    """Validate unprefixed git archive bytes, including when Python uses -O."""
    with tarfile.open(fileobj=io.BytesIO(archive), mode="r:") as tar:
        members = tar.getmembers()
        entries = {item.name: item for item in members}
        if len(entries) != len(members):
            raise ValueError("duplicate source archive member")

        def read_record(name):
            path = "Sources/LlamaCpp/vendoring/" + name
            if path not in entries or not entries[path].isfile():
                raise ValueError(f"missing source-release file: {path}")
            return tar.extractfile(entries[path]).read().decode()

        patches = patch_series(read_record("patches.txt"))
        _, upstream = sources(read_record("UPSTREAM.sha256"))
    executables = ["Scripts/test.sh", "App/Scripts/bundle.sh", "App/Scripts/searxng/prepare.sh",
                   "App/Scripts/check-no-ui-harness.sh", "Sources/LlamaCpp/vendoring/vendor.sh"]
    required = ["Package.swift", "Package.resolved", "LICENSE", "LICENSE-APACHE", "LICENSE-MLX",
                "LICENSE-GGML", "README.md", "Scripts/check_engine_source.py", "Scripts/verify_precompiled_metal.py",
                "Scripts/gguf_pair.py", "Scripts/tests/test_gguf_pair.py",
                "Scripts/stage_gguf.py", "Scripts/tests/test_stage_gguf.py",
                "App/Scripts/compile_metal.py", "App/Scripts/VerifyMetalLibrary.swift",
                "OPEN_SOURCE_LICENSES.md", "Vendor/swift-jinja/LICENSE",
                "Sources/LlamaCpp/vendoring/LICENSE-llama.cpp", "Sources/LlamaCpp/vendoring/LICENSE-nlohmann-json",
                "App/Resources/Info.plist", "App/Resources/AppIcon.icns", "App/Resources/Mference.entitlements",
                "App/Resources/Scenery/Moonrise.png", "App/Resources/Scenery/Morning.png", "App/Resources/Fonts/OFL.txt",
                "App/Resources/SearXNG/settings.yml",
                "App/Resources/SearXNG/OPEN_SOURCE_LICENSES.md", "App/Resources/SearXNG/SOURCES.md",
                "App/Scripts/OfflineInstaller/Gemma.txt", "App/Scripts/OfflineInstaller/Package.swift",
                "App/Scripts/OfflineInstaller/Sources/MferenceInstaller/Installer.swift",
                "App/Scripts/OfflineInstaller/Sources/MferenceInstaller/InstallerApp.swift",
                "App/Scripts/OfflineInstaller/ImageTests/OfflineImageInstallTests.swift",
                "App/Scripts/searxng/stage_python.py",
                "App/Scripts/offline_installer.py", "Tests/LlamaCpp/SwiftQwenProjectionTests.swift",
                "App/Scripts/searxng/prepare.sh", "App/Scripts/searxng/pins.env", "App/Scripts/searxng/wheels.lock",
                "Scripts/server_stream_bench.py", "Tests/LlamaCpp/MiniCPMProjectionTests.swift",
                "Tests/LlamaCpp/GemmaResidualTests.swift", "Tests/LlamaCpp/MiniCPMReductionTests.swift",
                "Sources/MferenceEngine/LlamaSampler.swift", "Tests/MferenceEngine/LlamaSelectionTests.swift",
                "Tests/LlamaCpp/GemmaAttentionTests.swift", "docs/GGUF_BENCHMARKS.md",
                "docs/benchmark-prompts/everyday-v1/mail.json",
                "docs/benchmark-prompts/everyday-v1/meeting.json", "docs/benchmark-prompts/everyday-v1/files.json",
                "docs/benchmark-prompts/real-generation-v1/short-explanation.json", "docs/benchmark-prompts/real-generation-v1/long-synthesis.json",
                "Vendor/swift-jinja/Package.swift", "App/Package.swift", "App/Package.resolved",
                "App/Sources/MferenceMac/main.swift", "Sources/MferenceEngine/ProductWeights.swift",
                "Sources/MferenceEngine/LlamaBackend.swift", "Tests/LlamaCpp/PrefillTileTests.swift",
                "Sources/LlamaCpp/ggml/src/ggml-common.h",
                "Sources/LlamaCpp/ggml/src/ggml-metal/ggml-metal-impl.h",
                "Sources/LlamaCpp/ggml/src/ggml-metal/kernels/mul_mm.metal", *executables]
    required.extend("Sources/LlamaCpp/vendoring/" + patch for patch in patches)
    required.extend("Sources/LlamaCpp/" + path for path in upstream.keys() | LOCAL)
    for name in required:
        if name not in entries or not entries[name].isfile():
            raise ValueError(f"missing source-release file: {name}")
    for name in executables:
        if not entries[name].mode & 0o111:
            raise ValueError(f"source archive loses executable bit: {name}")
    for prefix in ["Sources/Mference/Metal/", "Sources/MferenceCLI/", "Sources/MferenceServer/",
                   "Sources/MferenceRepack/", "Vendor/swift-jinja/Sources/Jinja/",
                   "Vendor/swift-jinja/Tests/JinjaTests/", "Tests/"]:
        if not any(name.startswith(prefix) and item.isfile() for name, item in entries.items()):
            raise ValueError(f"missing source-release directory: {prefix}")
    for name, item in entries.items():
        parts = PurePosixPath(name).parts
        if (name.startswith(("/", "App/build/")) or ".." in parts or not parts
                or name.lower().endswith((".gguf", ".gguf_file", ".metallib"))
                or any(part in {".git", ".build", ".env", ".venv", ".codex", "__pycache__",
                               "scratch", "webui-secret-key"}
                       or part.endswith(".gturbo") or part.startswith(".env.") for part in parts)):
            raise ValueError(f"unexpected private/build/model payload: {name}")
        # The package currently needs only regular files and directories. Do
        # not distribute links or special entries with extraction side effects.
        if not (item.isfile() or item.isdir()):
            raise ValueError(f"unsupported source archive member: {name}")
    return len(entries)


def main():
    archive = subprocess.run(["git", "archive", "--format=tar", "HEAD"], check=True, capture_output=True).stdout
    count = validate_archive(archive)
    print(f"source archive: {count} entries; required files, scripts, resources and exclusions pass")


if __name__ == "__main__":
    main()
