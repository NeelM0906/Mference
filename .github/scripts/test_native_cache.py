#!/usr/bin/env python3
"""Tests for the native compilation cache, with a stand-in toolchain.

The stand-ins behave as clang-cache does where it matters: a store keyed by the
source and its path, remarks on stderr, and the ways a damaged store fails.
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
  case "$1" in -o) out=$2 ;; -MF) deps=$2 ;; *.cpp | *.c) in=$1 ;; esac
  shift
done
[[ -n "$out" ]] || exit 0
if [[ -n "$deps" ]]; then echo "written by clang" >"$deps"; fi
if [[ -n "$CLANG_STATUS" ]]; then exit "$CLANG_STATUS"; fi
if grep -q '#error' "$in"; then echo "$in:1:2: error: stop" >&2; exit 1; fi
if grep -q '#warning' "$in"; then echo "$in:1:2: warning: careful" >&2; fi
{ echo "debug $RANDOM"; cat "$in"; } >"$out"
'''
LAUNCHER = r'''#!/bin/bash
echo "launcher $LLVM_CACHE_CAS_PATH" >>"$(dirname "$0")/calls"
for a in "$@"; do
  case "$a" in
    *.cpp) in=$a ;;
    -fcxx-modules)
      if [[ "$LLVM_CACHE_WARNINGS" == 1 ]]; then
        echo "warning: caching disabled because -fmodules is enabled [-Wclang-cache]" >&2
      fi
      exec "$@" ;;
  esac
  case "$p" in -o) out=$a ;; -MF) deps=$a ;; esac
  p=$a
done
fail() { echo "fatal error: $1" >&2; exit "$2"; }
mkdir -p "$LLVM_CACHE_CAS_PATH" 2>/dev/null || fail "CAS cannot be initialized" 1
entry=$LLVM_CACHE_CAS_PATH/$({ echo "$in"; cat "$in"; } | cksum | tr ' ' -)
# The kind of damage, then the files that the store held by then.
case "$(cat "$LLVM_CACHE_CAS_PATH/damage" 2>/dev/null)" in
  all*) fail $'bad magic \xff' 1 ;; # a message can quote damaged text
  old*"${entry##*/}"*) fail "corrupt internal reference" 1 ;;
  new*"${entry##*/}"*) ;;
  new*) fail "unable to load a node" 1 ;;
  silent*) fail "missing object" 0 ;;
esac
if [[ -f "$entry" ]]; then
  echo "remark: compile job cache hit for 'llvmcas://1' => 'llvmcas://2' [-Rcompile-job-cache-hit]" >&2
  if [[ -n "$deps" ]]; then echo "written by the cache" >"$deps"; fi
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
        return subprocess.run([self.work / "bin/clang", *flags, "-MD", "-MT", "dependencies", "-MF", f"{source}.d",
                               "-c", source, "-o", f"{source}.o"],
                              capture_output=True, text=True, errors="replace",
                              env=dict(os.environ) if env is None else env)

    def outcomes(self):
        return [outcome for outcome, _, _ in native_cache.entries(self.work)]

    def calls(self):
        return [line.split()[0] for line in (self.tools / "calls").read_text().splitlines()]

    def damage(self, kind):
        """Make the launcher fail for "all" files, only for "old" or "new" ones, or stay "silent"."""
        store = self.work / "store"
        store.mkdir(exist_ok=True)
        (store / "damage").write_text(" ".join([kind, *(file.name for file in store.iterdir())]))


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

    def test_a_source_the_launcher_declines_compiles_only_once(self):
        done = self.compile(self.source("modules.cpp", "#warning\n"), "-fmodules", "-fcxx-modules",
                            env={"PATH": "/usr/bin:/bin"})
        self.assertEqual(done.returncode, 0)
        self.assertEqual(self.calls(), ["launcher", "clang"])
        self.assertEqual(self.outcomes(), ["plain"])
        self.assertRegex(done.stderr, r"\A\S.*warning: careful\n\Z")

    def test_an_unusable_store_compiles_plainly(self):
        (self.work / "store").write_text("not a directory")
        self.assertEqual(self.compile(self.one).returncode, 0)
        self.assertIn("int one;", pathlib.Path(f"{self.one}.o").read_text())
        self.assertEqual(self.outcomes(), ["fallback"])

    def test_a_launcher_that_succeeds_without_an_object_compiles_plainly(self):
        self.damage("silent")
        done = self.compile(self.one)
        self.assertEqual(done.returncode, 0)
        self.assertIn("int one;", pathlib.Path(f"{self.one}.o").read_text())
        self.assertEqual(self.outcomes(), ["fallback"])
        self.assertRegex(done.stderr, r"\Awarning: clang-cache failed .*: fatal error: missing object\n\Z")

    def test_a_compile_error_still_fails_with_one_message(self):
        done = self.compile(self.source("broken.cpp", "#error\n"))
        self.assertEqual(done.returncode, 1)
        self.assertEqual(done.stderr.count("error: stop"), 1)
        self.assertEqual(self.compile(self.one, env=dict(os.environ, CLANG_STATUS="7")).returncode, 7)
        self.assertEqual(self.outcomes(), ["failed", "failed"])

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

    def test_a_check_leaves_only_the_files_of_the_build(self):
        def files():
            return {str(path.relative_to(self.root)) for path in self.root.rglob("*") if self.tools not in path.parents}

        # SwiftPM's newer build system names two more outputs.
        flags = ["--serialize-diagnostics", f"{self.one}.dia", "-index-store-path", f"{self.one}.index"]
        self.compile(self.one, *flags)
        built = files()
        self.assertLessEqual({"one.cpp.o", "one.cpp.d"}, built)
        # The check passes, then its own compilation fails, then the objects differ.
        for status, outcome, left in ((0, "checked", built), (7, "mismatch", built - {"one.cpp.o"}),
                                      (1, "mismatch", built - {"one.cpp.o"})):
            if status == 1:
                for entry in (self.work / "store").iterdir():
                    entry.write_text("int changed;\n")
            done = self.compile(self.one, *flags, env=dict(os.environ, CLANG_STATUS="7" if status == 7 else ""))
            self.assertEqual((done.returncode, self.outcomes()[-1]), (status, outcome))
            self.assertEqual(files(), left)
            self.assertEqual(pathlib.Path(f"{self.one}.d").read_text(), "written by the cache\n")
            self.assertNotIn(f"{self.one}.", (self.tools / "calls").read_text().splitlines()[-1])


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
        self.nearby = self.key.rsplit("-", 1)[0] + "-0123456789abcdef"
        return self.command("open")

    def first_run(self):
        """Fill a store and keep it as the save step would."""
        self.start()
        self.build()
        self.assertEqual(self.command("report")[0], {"save": "true"})
        shutil.copytree(self.work / "store", self.root / "saved")

    def restore(self, matched, damage=""):
        """Open the kept store in another run that found it under the matched key."""
        self.command("prepare")
        shutil.copytree(self.root / "saved", self.work / "store")
        self.damage(damage)
        self.restored = matched
        return self.command("open")

    def test_a_retry_reuses_what_the_first_run_saved(self):
        outputs, _ = self.start()
        self.assertEqual(outputs, {"cc": str(self.work / "bin/clang")})
        self.build()
        outputs, printed = self.command("report")
        self.assertEqual(outputs, {"save": "true"})
        self.assertIn("for 3 of 3 llama.cpp C++ files", printed)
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

    def test_a_restored_store_is_tried_then_kept(self):
        self.first_run()
        for matched, kept in ((self.key, "already stored under this key"), (self.nearby, "not uploaded: nothing new")):
            with self.subTest(matched=matched):
                (self.tools / "calls").write_text("")
                outputs, printed = self.restore(matched)
                self.assertEqual((list(outputs), "::warning" in printed), (["cc"], False))
                self.assertIn(f"launcher {self.work / 'store'}", (self.tools / "calls").read_text().splitlines())
                self.build()
                outputs, printed = self.command("report")
                self.assertEqual(outputs, {})
                self.assertIn("| reused | 3 |", printed)
                self.assertIn(f"Restored: `{matched}`. Store: 0 MB, {kept}.", printed)

    def test_a_restored_store_that_fails_is_discarded(self):
        self.first_run()
        for damage in ("all", "old", "new", "silent"):
            with self.subTest(damage=damage):
                outputs, printed = self.restore(self.nearby, damage)
                self.assertFalse((self.work / "store").exists())
                self.assertEqual(list(outputs), ["cc"])
                self.assertIn("fatal error: ", printed)
                self.assertIn("::warning title=Native compilation cache::discarded the restored store", printed)

    def test_a_fresh_store_replaces_a_discarded_one_unless_it_has_the_same_key(self):
        self.first_run()
        for matched, save, kept in (
                (self.nearby, {"save": "true"}, "eligible for upload"),
                (self.key, {}, "not uploaded: the discarded store keeps this key until someone deletes it")):
            with self.subTest(matched=matched):
                self.restore(matched, "all")
                self.build()
                outputs, printed = self.command("report")
                self.assertIn("| compiled and added | 3 |", printed)
                self.assertEqual(outputs, save)
                self.assertIn(f"Restored: `{matched}`, but discarded as unusable. Store: 0 MB, {kept}.", printed)

    def test_a_launcher_that_always_fails_is_not_blamed_on_the_store(self):
        self.first_run()
        (self.tools / "clang-cache").write_text("#!/bin/bash\nexit 1\n")
        outputs, printed = self.restore(self.key)
        self.assertEqual(outputs, {})
        self.assertIn("::warning title=Native compilation cache::clang-cache did not reuse", printed)
        self.assertNotIn("discarded", printed)

    def test_trial_compilations_are_never_counted(self):
        self.first_run()
        self.restore(self.key)
        self.build()
        reports = [self.command("report")[1] for _ in range(2)]
        self.assertEqual(reports[0], reports[1])
        self.assertIn("| reused | 3 |", reports[0])
        self.assertIn("| compiled and added | 0 |", reports[0])
        self.assertIn("3 equal, 0 different", reports[0])

    def test_files_the_cache_fails_for_still_count_as_compiled(self):
        for failures in (1, 3):
            with self.subTest(failures=failures):
                self.start()
                self.build(sorted(self.sources)[failures:])
                self.damage("all")
                self.build(sorted(self.sources)[:failures])
                (self.work / "store/damage").unlink()
                outputs, printed = self.command("report")
                self.assertEqual(outputs, {})
                self.assertNotIn("SwiftPM did not run", printed)
                self.assertIn("not uploaded: the cache failed at least once", printed)
                self.assertIn(f"for 3 of 3 llama.cpp C++ files. The cache handled {3 - failures} of them.", printed)
                self.assertIn(f"| cache failed, compiled plainly | {failures} |", printed)
                self.assertIn(f"::warning title=Native compilation cache::files that plain clang compiled because "
                              f"the cache failed: {failures}\n", printed)

    def test_a_compile_error_is_not_a_cache_failure(self):
        self.start()
        broken = sorted(self.sources)[0]
        self.source(broken, "#error\n")
        self.assertEqual(self.compile(broken).returncode, 1)
        self.assertNotIn("::warning", self.command("report")[1])
        self.build(self.sources - {broken})
        outputs, printed = self.command("report")
        self.assertEqual(outputs, {})
        self.assertIn("for 3 of 3 llama.cpp C++ files. The cache handled 2 of them.", printed)
        self.assertIn("| cache failed, compiled plainly | 0 |", printed)
        self.assertIn("| did not compile | 1 |", printed)
        self.assertIn("not uploaded: the build did not compile every native file", printed)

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
        (self.tools / "xcrun").write_text("#!/bin/bash\necho no developer tools >&2\nexit 72\n")
        outputs, printed = self.command("prepare")
        self.assertEqual(outputs, {})
        self.assertRegex(printed, "::warning .*no developer tools")

    def test_the_key_separates_toolchains_jobs_and_only_pull_requests_look_nearby(self):
        keys = [self.command("prepare")[0]["key"], self.command("prepare", job="application")[0]["key"]]
        (self.tools / "version").write_text("clang 2\n")
        keys.append(self.command("prepare")[0]["key"])
        self.assertEqual(len(set(keys)), 3)
        self.assertEqual(self.command("prepare")[0]["nearby"], "")
        outputs, _ = self.command("prepare", event="pull_request")
        self.assertTrue(outputs["nearby"] and outputs["key"].startswith(outputs["nearby"]))

    def test_the_key_follows_the_native_sources_and_the_jobs_own_manifests(self):
        repo = self.root / "repo"

        def keys(changed):
            (repo / changed).write_text("2\n")
            subprocess.run(["git", "-C", repo, "add", "."], check=True)
            return {job: self.command("prepare", job=job)[0]["key"] for job in ("test", "application")}

        names = ("README.md", "Package.swift", "App/Package.swift", f"{native_cache.NATIVE}/ggml.cpp")
        for name in names:
            (repo / name).parent.mkdir(parents=True, exist_ok=True)
            (repo / name).write_text("1\n")
        subprocess.run(["git", "init", "-q", repo], check=True)
        with mock.patch.object(native_cache, "REPO", repo):
            states = [keys(name) for name in names]
        changed = [{job for job in old if old[job] != new[job]} for old, new in zip(states, states[1:])]
        self.assertEqual(changed, [{"test", "application"}, {"application"}, {"test", "application"}])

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

    @unittest.skipUnless(sys.platform == "darwin", "needs Xcode's compiler")
    def test_this_macs_own_toolchain_finds_a_damaged_store(self):
        self.tools = pathlib.Path("/usr/bin")
        self.first_run()
        # Without its index a store still takes new files. Only the one that
        # every report leaves in it can tell.
        for lost in ("*.index", "nothing"):
            with self.subTest(lost=lost):
                self.command("prepare")
                shutil.copytree(self.root / "saved", self.work / "store")
                for file in (self.work / "store").rglob(lost):
                    file.unlink()
                self.restored = self.nearby
                outputs, printed = self.command("open")
                self.assertEqual(list(outputs), ["cc"], printed)
                self.assertEqual((self.work / "store").exists(), lost == "nothing", printed)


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
