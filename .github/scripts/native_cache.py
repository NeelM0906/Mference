#!/usr/bin/env python3
"""Reuse the native C++ objects of CI's debug builds (docs/CI.md).

`prepare` names the store to restore. `open` proves that this Xcode's
clang-cache works and installs native-cc.sh over the store. `report` says what
the build reused and whether the store may be uploaded; the save step that
follows logs the upload itself. When anything is missing they say why and set no
output, so SwiftPM compiles everything as it does without them.
"""
import hashlib
import os
import pathlib
import platform
import random
import shlex
import shutil
import subprocess
import sys
import tempfile

HERE = pathlib.Path(__file__).resolve().parent
REPO = HERE.parents[1]
NATIVE = "Sources/LlamaCpp"
# The largest store to save, before compression. One debug build fills 0.6 GB,
# and its archive is about 0.1 GB.
LIMIT = 1 << 30
# Files each run compiles again and compares, where their object was reused.
CHECKED = 3


class Unavailable(Exception):
    pass


def run(*command):
    return subprocess.run([str(word) for word in command], check=True, capture_output=True, text=True,
                          cwd=REPO).stdout.strip()


def digest(*parts):
    return hashlib.sha256("\n".join(map(str, parts)).encode()).hexdigest()[:16]


def native_sources():
    """The C++ files SwiftPM compiles in the LlamaCpp target."""
    return {str(REPO / name) for name in run("git", "ls-files", f"{NATIVE}/*.cpp").splitlines()
            if not name.startswith(f"{NATIVE}/vendoring/")}


def install(work, clang, checked):
    """Put the wrapper and its settings in work/bin, over the store in work."""
    (work / "bin").mkdir(parents=True)
    shutil.copy(HERE / "native-cc.sh", work / "bin/clang")
    values = {"clang": clang, "work": work, "checked": f"|{'|'.join(map(str, checked))}|"}
    # The launcher's other object format rewrites debug information and is slower.
    exported = {"LLVM_CACHE_CAS_PATH": work / "store", "CLANG_CACHE_DISABLE_MCCAS": 1}
    (work / "bin/settings").write_text(
        "".join(f"{name}={shlex.quote(str(value))}\n" for name, value in values.items())
        + "".join(f"export {name}={shlex.quote(str(value))}\n" for name, value in exported.items()))


def compile_canary(work):
    """Compile a small file twice and return what the wrapper logged for it.

    The second compilation must be a hit. It also leaves the store closed: after
    a miss its files stay at their full mapped size, about 40 GB.
    """
    source = work / "canary.cpp"
    source.write_text("#include <string>\nstd::string canary(int n) { return std::to_string(n); }\n")
    sdk = run("xcrun", "--sdk", "macosx", "--show-sdk-path")
    for _ in range(2):
        run(work / "bin/clang", "-isysroot", sdk, "-std=gnu++17", "-O0", "-g", "-c", source, "-o", work / "canary.o")
    return [outcome for outcome, _, name in entries(work) if name == str(source)]


def entries(work):
    log = work / "log"
    return [line.split("\t", 2) for line in log.read_text().splitlines()] if log.exists() else []


def set_outputs(**values):
    with open(os.environ["GITHUB_OUTPUT"], "a") as file:
        file.writelines(f"{name}={value}\n" for name, value in values.items())


def work_directory():
    return pathlib.Path(os.environ["RUNNER_TEMP"]) / "native-cache"


def find_clang():
    clang = run("xcrun", "--sdk", "macosx", "--find", "clang")
    if not pathlib.Path(f"{clang}-cache").exists():
        raise Unavailable(f"there is no clang-cache beside {clang}")
    return clang


def prepare():
    work, clang = work_directory(), find_clang()
    shutil.rmtree(work, ignore_errors=True)
    # The store finds objects by compiler, command and file contents. The key
    # only picks which store to download.
    version = run(clang, "--version")
    toolchain = digest(version, run("xcrun", "--sdk", "macosx", "--show-sdk-path"),
                       run("xcrun", "--sdk", "macosx", "--show-sdk-build-version"), REPO)
    prefix = f"native-debug-v1-{os.environ['GITHUB_JOB']}-{platform.machine()}-{toolchain}-"
    key = prefix + digest(run("git", "ls-files", "-s", "Package.swift", NATIVE))
    print(f"{version}\n{key}")
    # main starts each new store empty, so stores cannot grow from one to the next.
    pull_request = os.environ["GITHUB_EVENT_NAME"] == "pull_request"
    set_outputs(store=work / "store", key=key, nearby=prefix if pull_request else "")


def open_store():
    work, clang = work_directory(), find_clang()
    if (work / "store").exists() and not os.environ["RESTORED"]:
        # The cache action leaves what it unpacked before an error.
        shutil.rmtree(work / "store")
        print("discarded a store that was not restored completely")
    with tempfile.TemporaryDirectory() as directory:
        probe = pathlib.Path(directory)
        install(probe, clang, [probe / "canary.cpp"])
        if (outcomes := compile_canary(probe)) != ["miss", "hit", "checked"]:
            raise Unavailable(f"clang-cache did not reuse a test compilation: {', '.join(outcomes) or 'nothing logged'}")
    install(work, clang, random.sample(sorted(native_sources()), CHECKED))
    print(f"{work / 'bin/clang'} runs {clang}")
    set_outputs(cc=work / "bin/clang")


def report():
    work, key, restored = work_directory(), os.environ["KEY"], os.environ["RESTORED"]
    log = entries(work)
    files = {outcome: [float(seconds) for name, seconds, _ in log if name == outcome]
             for outcome in ("hit", "miss", "plain", "fallback", "checked", "mismatch")}
    sources = native_sources()
    compiled = sources & {source for outcome, _, source in log if outcome in ("hit", "miss")}
    canary = compile_canary(work)
    size = sum(file.stat().st_size for file in (work / "store").rglob("*") if file.is_file())
    if restored == key:
        kept = "already stored under this key"
    elif compiled != sources:
        kept = "not uploaded: the build did not compile every native file through the cache"
    elif files["fallback"] or files["mismatch"]:
        kept = "not uploaded: the cache failed during the build"
    elif not files["miss"]:
        kept = "not uploaded: nothing new"
    elif canary[-1:] != ["hit"] or size > LIMIT:
        kept = f"not uploaded: over the {LIMIT / 1e6:.0f} MB limit"
    else:
        kept = "eligible for upload"
        set_outputs(save="true")
    clang = run(work / "bin/clang", "--version").splitlines()[0]
    lines = [
        "### Native compilation cache", "",
        f"SwiftPM compiled {len(compiled)} of {len(sources)} llama.cpp C++ files through `{work / 'bin/clang'}` ({clang}).",
        "", "| | Files | Compiler seconds |", "|---|---:|---:|",
        f"| reused | {len(files['hit'])} | {sum(files['hit']):.0f} |",
        f"| compiled and added | {len(files['miss'])} | {sum(files['miss']):.0f} |",
        f"| not cacheable | {len(files['plain'])} | |",
        f"| cache failed, compiled plainly | {len(files['fallback'])} | |", "",
        f"Compiled again and compared: {len(files['checked'])} equal, {len(files['mismatch'])} different.",
        f"Restored: {f'`{restored}`' if restored else 'nothing'}. Store: {size / 1e6:.0f} MB, {kept}.",
    ]
    print(*lines, sep="\n")
    with open(os.environ["GITHUB_STEP_SUMMARY"], "a") as file:
        file.write("\n".join(lines) + "\n")
    if not compiled:
        raise Unavailable("SwiftPM did not run the compiler named by CC")


def main(command):
    try:
        {"prepare": prepare, "open": open_store, "report": report}[command]()
    except Exception as error:  # whatever it is, the build works without a cache
        detail = (getattr(error, "stderr", None) or "").strip().splitlines()[-1:]
        print(f"::warning title=Native compilation cache::{' '.join([str(error), *detail])}")


if __name__ == "__main__":
    main(sys.argv[1])
