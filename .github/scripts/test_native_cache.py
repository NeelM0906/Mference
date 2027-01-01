#!/usr/bin/env python3
"""Tests for the native compilation cache, with a stand-in toolchain.

The stand-ins behave as clang-cache does where it matters: a store keyed by the
source, remarks on stderr, and a failure when the store cannot be opened.
"""
import contextlib
import io
import os
import pathlib
import shutil
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

import native_cache
from test_ci_result import JOBS, NATIVE_STEPS, REPO

CLANG = r'''#!/bin/bash
echo "clang $*" >>"$(dirname "$0")/calls"
if [[ "$1" == --version ]]; then cat "$(dirname "$0")/version"; exit; fi
while [[ $# -gt 0 ]]; do
  case "$1" in -o) out=$2 ;; *.cpp | *.c) in=$1 ;; esac
  shift
done
[[ -n "$out" ]] || exit 0
if grep -q '#error' "$in"; then echo "$in:1:2: error: stop" >&2; exit 1; fi
if grep -q '#warning' "$in"; then echo "$in:1:2: warning: careful" >&2; fi
{ echo "debug $RANDOM"; cat "$in"; } >"$out"
'''
LAUNCHER = r'''#!/bin/bash
echo "launcher $*" >>"$(dirname "$0")/calls"
for a in "$@"; do case "$a" in *.cpp) in=$a ;; esac; [[ "$p" == -o ]] && out=$a; p=$a; done
mkdir -p "$LLVM_CACHE_CAS_PATH" 2>/dev/null ||
  { echo "fatal error: CAS cannot be initialized" >&2; exit 1; }
entry=$LLVM_CACHE_CAS_PATH/$(cksum <"$in" | tr ' ' -)
if [[ -f "$entry" ]]; then
  echo "remark: compile job cache hit for 'llvmcas://1' => 'llvmcas://2' [-Rcompile-job-cache-hit]" >&2
  cp "$entry" "$out"; exit
fi
echo "remark: compile job cache miss for 'llvmcas://1' [-Rcompile-job-cache-miss]" >&2
"$@" && cp "$out" "$entry"
'''
STRIP = '#!/bin/bash\ngrep -v "^debug" "$4" >"$3"\n'
XCRUN = r'''#!/bin/bash
case "$3" in --find) echo "$(dirname "$0")/clang" ;; *) echo "sdk 27" ;; esac
'''


class Case(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = pathlib.Path(directory.name).resolve() / "a runner's files"
        self.tools, self.work = self.root / "tools", self.root / "native-cache"
        self.tools.mkdir(parents=True)
        for name, text in (("clang", CLANG), ("clang-cache", LAUNCHER), ("strip", STRIP), ("xcrun", XCRUN)):
            (self.tools / name).write_text(text)
            (self.tools / name).chmod(0o755)
        (self.tools / "version").write_text("clang 1\n")
        self.sources = {self.source(f"{name}.cpp", f"int {name};\n") for name in ("one", "two", "three")}

    def source(self, name, text):
        (self.root / name).write_text(text)
        return str(self.root / name)

    def compile(self, source, *flags, env=None):
        return subprocess.run([self.work / "bin/clang", *flags, "-MF", f"{source}.d", "-c", source, "-o", f"{source}.o"],
                              capture_output=True, text=True, env=dict(os.environ) if env is None else env)

    def outcomes(self):
        return [outcome for outcome, _, _ in native_cache.entries(self.work)]

    def calls(self):
        return [line.split()[0] for line in (self.tools / "calls").read_text().splitlines()]


class WrapperTests(Case):
    def setUp(self):
        super().setUp()
        self.one = str(self.root / "one.cpp")
        native_cache.install(self.work, self.tools / "clang", [self.one])

    def test_a_cpp_file_is_added_then_reused_without_any_environment(self):
        bare = {"PATH": "/usr/bin:/bin"}
        two = str(self.root / "two.cpp")
        first = self.compile(two, env=bare)
        built = pathlib.Path(f"{two}.o").read_text()
        second = self.compile(two, env=bare)
        self.assertEqual((first.returncode, second.returncode, first.stderr + second.stderr), (0, 0, ""))
        self.assertEqual(pathlib.Path(f"{two}.o").read_text(), built)
        self.assertEqual(self.outcomes(), ["miss", "hit"])
        self.assertEqual([name for _, _, name in native_cache.entries(self.work)], [two, two])

    def test_everything_else_runs_plain_clang(self):
        plain = self.source("plain.c", "int plain;\n")
        self.assertEqual(self.compile(plain, "-fmodules").returncode, 0)
        # Xcode asks the compiler about itself like this.
        for arguments in (["--version"], ["-v", "-E", "-dM", "-x", "c", "-c", "/dev/null"]):
            self.assertEqual(subprocess.run([self.work / "bin/clang", *arguments], capture_output=True).returncode, 0)
        self.assertEqual(self.calls(), ["clang"] * 3)
        self.assertEqual(self.outcomes(), ["plain"])

    def test_warnings_reach_the_build_log(self):
        done = self.compile(self.source("careful.cpp", "#warning\n"))
        self.assertEqual(done.returncode, 0)
        self.assertRegex(done.stderr, r"\A\S.*warning: careful\n\Z")

    def test_an_unusable_store_compiles_plainly(self):
        (self.work / "store").write_text("not a directory")
        self.assertEqual(self.compile(self.one).returncode, 0)
        self.assertIn("int one;", pathlib.Path(f"{self.one}.o").read_text())
        self.assertEqual(self.outcomes(), ["fallback"])

    def test_a_compile_error_still_fails_with_one_message(self):
        done = self.compile(self.source("broken.cpp", "#error\n"))
        self.assertEqual(done.returncode, 1)
        self.assertEqual(done.stderr.count("error: stop"), 1)

    def test_a_checked_object_may_differ_only_in_debug_information(self):
        self.compile(self.one)
        self.assertEqual(self.compile(self.one).returncode, 0)
        self.assertEqual(self.outcomes(), ["miss", "hit", "checked"])
        for entry in (self.work / "store").iterdir():
            entry.write_text("debug 1\nint changed;\n")
        done = self.compile(self.one)
        self.assertEqual(done.returncode, 1)
        self.assertIn("returned a different object", done.stderr)
        self.assertFalse(pathlib.Path(f"{self.one}.o").exists())
        self.assertEqual(self.outcomes()[-1], "mismatch")


class CommandTests(Case):
    def setUp(self):
        super().setUp()
        sources = mock.patch.object(native_cache, "native_sources", lambda: self.sources)
        sources.start()
        self.addCleanup(sources.stop)
        self.restored = ""

    def command(self, name, job="test", event="push"):
        """Run one step and return the outputs it set and what it printed."""
        for file in ("output", "summary"):
            (self.root / file).write_text("")
        environment = dict(PATH=f"{self.tools}:{os.environ['PATH']}", RUNNER_TEMP=str(self.root), GITHUB_JOB=job,
                           GITHUB_EVENT_NAME=event, GITHUB_OUTPUT=str(self.root / "output"), RESTORED=self.restored,
                           GITHUB_STEP_SUMMARY=str(self.root / "summary"), KEY=getattr(self, "key", ""))
        printed = io.StringIO()
        with mock.patch.dict(os.environ, environment), contextlib.redirect_stdout(printed):
            native_cache.main(name)
        return dict(line.split("=", 1) for line in (self.root / "output").read_text().splitlines()), printed.getvalue()

    def build(self, sources=None):
        for source in sorted(self.sources if sources is None else sources):
            self.assertEqual(self.compile(source).returncode, 0)

    def start(self):
        outputs, _ = self.command("prepare")
        self.key = outputs["key"]
        return self.command("open")

    def test_a_retry_reuses_what_the_first_run_saved(self):
        outputs, _ = self.start()
        self.assertEqual(outputs, {"cc": str(self.work / "bin/clang")})
        self.build()
        outputs, printed = self.command("report")
        self.assertEqual(outputs, {"save": "true"})
        self.assertIn("compiled 3 of 3 llama.cpp C++ files", printed)
        self.assertIn("| compiled and added | 3 |", printed)

        shutil.copytree(self.work / "store", self.root / "saved")
        self.command("prepare")
        self.assertFalse(self.work.exists())
        shutil.copytree(self.root / "saved", self.work / "store")
        self.restored = self.key
        self.command("open")
        self.build()
        # One new object does not replace the store already saved under the key.
        self.build([self.source("dependency.cpp", "int dependency;\n")])
        outputs, printed = self.command("report")
        self.assertEqual(outputs, {})
        self.assertIn("| reused | 3 |", printed)
        self.assertIn("3 equal, 0 different", printed)
        self.assertEqual((self.root / "summary").read_text(), printed)

    def test_a_partly_restored_store_is_discarded(self):
        self.command("prepare")
        (self.work / "store").mkdir(parents=True)
        (self.work / "store/partial").write_text("")
        outputs, printed = self.command("open")
        self.assertIn("discarded a store", printed)
        self.assertFalse((self.work / "store").exists())
        self.assertIn("cc", outputs)

    def test_no_cache_means_no_output_and_no_failure(self):
        (self.tools / "clang-cache").write_text(LAUNCHER.replace("if [[ -f", "if false && [[ -f"))
        outputs, printed = self.start()
        self.assertEqual(outputs, {})
        self.assertIn("::warning title=Native compilation cache::clang-cache did not reuse", printed)
        (self.tools / "clang-cache").unlink()
        for name in ("prepare", "open", "report"):
            outputs, printed = self.command(name)
            self.assertEqual(outputs, {})
            self.assertIn("::warning", printed)

    def test_the_key_separates_toolchains_jobs_and_only_pull_requests_look_nearby(self):
        keys = [self.command("prepare")[0]["key"], self.command("prepare", job="application")[0]["key"]]
        (self.tools / "version").write_text("clang 2\n")
        keys.append(self.command("prepare")[0]["key"])
        self.assertEqual(len(set(keys)), 3)
        self.assertEqual(self.command("prepare")[0]["nearby"], "")
        outputs, _ = self.command("prepare", event="pull_request")
        self.assertTrue(outputs["nearby"] and outputs["key"].startswith(outputs["nearby"]))

    def test_an_incomplete_failed_or_oversized_store_is_not_saved(self):
        self.start()
        self.build(sorted(self.sources)[:2])
        outputs, printed = self.command("report")
        self.assertEqual(outputs, {})
        self.assertIn("2 of 3", printed)
        self.build()
        with mock.patch.object(native_cache, "LIMIT", 1):
            self.assertEqual(self.command("report")[0], {})
        self.assertEqual(self.command("report")[0], {"save": "true"})
        with (self.work / "log").open("a") as log:
            log.write("fallback\t0\tone.cpp\n")
        self.assertEqual(self.command("report")[0], {})

    def test_a_store_that_cannot_be_closed_is_not_saved(self):
        self.start()
        self.build()
        (self.tools / "clang-cache").write_text("#!/bin/bash\nexit 1\n")
        outputs, printed = self.command("report")
        self.assertEqual(outputs, {})
        self.assertIn("not uploaded: the cache failed", printed)

    def test_a_build_that_ignored_cc_is_reported(self):
        self.start()
        outputs, printed = self.command("report")
        self.assertEqual(outputs, {})
        self.assertIn("SwiftPM did not run the compiler named by CC", printed)

    @unittest.skipUnless(sys.platform == "darwin", "needs Xcode's compiler")
    def test_this_macs_own_toolchain_passes_the_check(self):
        self.tools = pathlib.Path("/usr/bin")
        outputs, printed = self.start()
        self.assertEqual(outputs, {"cc": str(self.work / "bin/clang")}, printed)


class WorkflowTests(unittest.TestCase):
    def steps(self, job):
        return {item.get("name", item.get("uses")): item for item in JOBS[job]["steps"]}

    def test_only_debug_builds_get_the_cached_compiler(self):
        users = {(job, name) for job in JOBS for name, item in self.steps(job).items() if "CC" in item.get("env", {})}
        self.assertEqual(users, {
            ("test", "Run serial tests"), ("application", "Run the Mac app tests with fake services"),
            ("application", "Check the Mac scripts and round-trip an ad hoc fixture DMG"),
            ("application", "Verify the Offstage Mac harness without launching it")})
        for job in JOBS.values():
            self.assertNotIn("env", job)
            for item in job["steps"]:
                self.assertNotIn("GITHUB_ENV", item.get("run", ""))
        self.assertIn("-c release", self.steps("test")["Build the release app executable"]["run"])

    def test_a_release_never_opens_the_cache(self):
        self.assertEqual(self.steps("test")[NATIVE_STEPS[0]]["if"],
                         "vars.CI_NATIVE_CACHE != 'off' && "
                         "(github.event_name == 'pull_request' || github.event_name == 'push')")
        release = (REPO / ".github/workflows/source-release.yml").read_text()
        self.assertIn("workflow_dispatch:", release)
        self.assertNotIn("cache", release)

    def test_the_cache_holds_downloads_and_the_native_store_only(self):
        kept = {line.strip() for job in JOBS.values() for item in job["steps"]
                if "actions/cache" in item.get("uses", "") for line in item["with"]["path"].splitlines()}
        self.assertEqual(kept, {"~/Library/Caches/org.swift.swiftpm/repositories",
                                "~/Library/Caches/org.swift.swiftpm/artifacts", "${{ steps.native.outputs.store }}"})

    def test_both_jobs_open_the_store_before_they_build_and_keep_it_after(self):
        for job, build in (("test", "Run serial tests"), ("application", "Run the Mac app tests with fake services")):
            names = list(self.steps(job))
            order = [names.index(name) for name in (*NATIVE_STEPS[:3], build, *NATIVE_STEPS[3:])]
            self.assertEqual(order, list(range(order[0], order[0] + 6)))
            for name in NATIVE_STEPS:
                self.assertEqual(self.steps(job)[name], self.steps("test")[name])


if __name__ == "__main__":
    unittest.main()
