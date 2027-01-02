#!/usr/bin/env python3
"""Tests for the CI workflow's routing and its required result.

They run the classify step and the gate command exactly as ci.yml has them
(stdlib and the system Ruby's YAML reader only, no model, no network).
"""
import itertools
import json
import os
import pathlib
import subprocess
import sys
import tempfile
import unittest

from ci_result import EXPECTED, problems

HERE = pathlib.Path(__file__).resolve().parent
REPO = HERE.parents[1]
WORKFLOW = json.loads(subprocess.check_output(
    ["ruby", "-ryaml", "-rjson", "-e",
     "puts JSON.generate(YAML.safe_load(File.read(ARGV[0]), aliases: true))",
     str(REPO / ".github/workflows/ci.yml")], env=dict(os.environ, LANG="en_US.UTF-8")))
JOBS = WORKFLOW["jobs"]
NATIVE_STEPS = ["Name the native compilation cache", "Restore native compilations", "Check the native compiler cache",
                "Report native cache reuse", "Save native compilations"]


def step(job, name):
    return next(item for item in JOBS[job]["steps"] if item.get("name") == name)


def results(scope, **changed):
    """What a clean run of a scope hands the gate, with some jobs changed."""
    needs = {job: {"result": result, "outputs": {}} for job, result in EXPECTED[scope].items()}
    needs["changes"]["outputs"] = {"scope": scope}
    for job, result in changed.items():
        needs[job]["result"] = result
    return needs


class GateTests(unittest.TestCase):
    def test_each_scope_passes_only_with_its_own_jobs(self):
        outcomes = ("success", "failure", "cancelled", "skipped")
        for scope, expected in EXPECTED.items():
            for combination in itertools.product(outcomes, repeat=len(expected)):
                run = dict(zip(expected, combination))
                with self.subTest(scope=scope, **run):
                    found = problems("pull_request", "false", results(scope, **run))
                    self.assertEqual(found == [], run == expected, found)

    def test_code_needs_both_macs_and_the_linux_checks(self):
        self.assertEqual(set(EXPECTED["full"].values()), {"success"})
        self.assertEqual(set(EXPECTED["full"]), {"changes", "docs", "test", "application"})

    def test_a_draft_never_passes(self):
        skipped = dict.fromkeys(EXPECTED["full"], "skipped")
        for draft in ("true", "", "null", "False"):
            with self.subTest(draft=draft):
                # Not when its jobs were skipped, and not with an earlier green run's results.
                self.assertTrue(problems("pull_request", draft, results("full", **skipped)))
                self.assertTrue(problems("pull_request", draft, results("full")))
        self.assertEqual(problems("pull_request", "false", results("full")), [])

    def test_a_missing_or_unknown_classification_fails(self):
        for scope in (None, "", "t0", "FULL", "docs site"):
            with self.subTest(scope=scope):
                needs = results("full")
                needs["changes"]["outputs"] = {} if scope is None else {"scope": scope}
                self.assertTrue(problems("pull_request", "false", needs))
        self.assertTrue(problems("pull_request", "false", {}))

    def test_a_missing_or_unknown_job_fails(self):
        for job in EXPECTED["full"]:
            with self.subTest(missing=job):
                needs = results("full")
                del needs[job]
                self.assertTrue(problems("pull_request", "false", needs))
        self.assertTrue(problems("pull_request", "false", dict(results("full"), extra={"result": "success"})))

    def test_only_a_diff_can_narrow_the_run(self):
        for event in ("workflow_dispatch", "schedule", ""):
            with self.subTest(event=event):
                self.assertEqual(problems(event, "", results("full")), [])
                self.assertTrue(problems(event, "", results("docs")))
        self.assertEqual(problems("push", "", results("site")), [])

    def test_the_command_exits_with_the_verdict(self):
        gate = step("result", "Require every job this change needs")
        self.assertEqual(set(gate["env"]), {"EVENT", "DRAFT", "NEEDS"})
        good = json.dumps(results("full"))
        for needs, draft, code in ((good, "false", 0), (good, "true", 1), ("", "false", 1), ("[]", "false", 1),
                                   ("{", "false", 1), (json.dumps(results("full", application="failure")), "false", 1)):
            with self.subTest(needs=needs[:40], draft=draft):
                done = subprocess.run(["bash", "-e", "-c", gate["run"]], cwd=REPO, capture_output=True, text=True,
                                      env=dict(os.environ, EVENT="pull_request", DRAFT=draft, NEEDS=needs))
                self.assertEqual(done.returncode, code, done.stdout + done.stderr)
                self.assertEqual("::error::" in done.stdout, code == 1)


class WorkflowTests(unittest.TestCase):
    def test_the_result_waits_for_every_job_and_cannot_be_skipped(self):
        self.assertEqual(set(JOBS["result"]["needs"]), set(JOBS) - {"result"})
        self.assertEqual(set(JOBS) - {"result"}, set(EXPECTED["full"]))
        self.assertEqual(JOBS["result"]["if"], "${{ always() }}")

    def test_only_the_native_cache_steps_may_fail_quietly(self):
        quiet = {(name, item["name"]) for name, job in JOBS.items() for item in job["steps"] if "continue-on-error" in item}
        self.assertEqual(quiet, {(name, item) for name in ("test", "application") for item in NATIVE_STEPS})
        self.assertFalse([name for name, job in JOBS.items() if "continue-on-error" in job])

    def test_only_a_pull_request_into_main_reports_the_required_name(self):
        self.assertEqual(JOBS["result"]["name"],
                         "${{ github.event_name == 'pull_request' && github.event.pull_request.base.ref == 'main'"
                         " && 'CI result' || format('CI result ({0})',"
                         " github.event.pull_request.base.ref || github.event_name) }}")

    def test_a_draft_reruns_when_it_is_ready_and_stops_when_it_is_not(self):
        types = WORKFLOW["true"]["pull_request"]["types"]
        self.assertLessEqual({"opened", "synchronize", "reopened", "ready_for_review", "converted_to_draft"}, set(types))
        self.assertIs(WORKFLOW["concurrency"]["cancel-in-progress"], True)
        for job in ("changes", "docs"):
            self.assertEqual(JOBS[job]["if"],
                             "github.event_name != 'pull_request' || github.event.pull_request.draft == false")

    def test_both_macs_run_the_whole_suites_for_code(self):
        for job in ("test", "application"):
            self.assertEqual(JOBS[job]["needs"], "changes")
            self.assertEqual(JOBS[job]["if"], "needs.changes.outputs.scope == 'full'")
        suites = [item["run"] for job in ("test", "application") for item in JOBS[job]["steps"]
                  if "Scripts/test.sh" in item.get("run", "")]
        self.assertEqual(len(suites), 3)
        for command in suites:
            self.assertNotRegex(command, r"--(skip|filter)\b")


class RoutingTests(unittest.TestCase):
    """The classify step, run in a small repository."""

    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = pathlib.Path(directory.name) / "repository"
        self.root.mkdir()
        self.git("init", "-q", "-b", "main")
        self.write(".github/scripts/ci-scope.sh", (HERE / "ci-scope.sh").read_text())
        self.write("Sources/MferenceEngine/A.swift", "let a = 1\n" * 20)
        self.base = self.commit("docs/GUIDE.md")

    def git(self, *arguments):
        return subprocess.check_output(
            ["git", "-c", "user.name=CI", "-c", "user.email=ci@example.invalid", "-c", "commit.gpgsign=false",
             "-c", "core.hooksPath=/dev/null", *arguments], cwd=self.root, text=True).strip()

    def write(self, path, text):
        (self.root / path).parent.mkdir(parents=True, exist_ok=True)
        (self.root / path).write_text(text)

    def commit(self, *paths):
        for path in paths:
            self.write(path, f"{path} {len(self.git('rev-list', '--all'))}\n")
        self.git("add", "-A")
        self.git("commit", "-q", "-m", "change")
        return self.git("rev-parse", "HEAD")

    def route(self, event, base, head):
        output = self.root.with_name("output")
        output.write_text("")
        subprocess.run(["bash", "-e", "-c", step("changes", "Classify changed paths")["run"]], cwd=self.root,
                       check=True, capture_output=True,
                       env=dict(os.environ, EVENT=event, BASE=base, HEAD=head, GITHUB_OUTPUT=str(output)))
        return output.read_text()

    def test_linux_only_changes(self):
        guide = self.commit("docs/GUIDE.md")
        for event in ("pull_request", "push"):
            self.assertEqual(self.route(event, self.base, guide), "scope=docs\n")
        self.assertEqual(self.route("pull_request", self.base, self.commit("site/index.html")), "scope=site\n")

    def test_code_runs_everything_on_pull_requests_and_pushes(self):
        for path in ("Sources/MferenceEngine/B.swift", "Sources/MferenceServer/B.swift", "Scripts/a.py", "App/a.swift"):
            base = self.git("rev-parse", "HEAD")
            head = self.commit(path)
            for event in ("pull_request", "push"):
                with self.subTest(path=path, event=event):
                    self.assertEqual(self.route(event, base, head), "scope=full\n")

    def test_a_pull_request_counts_all_its_commits_and_a_push_its_own(self):
        code = self.commit("Sources/MferenceEngine/B.swift")
        guide = self.commit("docs/GUIDE.md")
        self.assertEqual(self.route("pull_request", self.base, guide), "scope=full\n")
        self.assertEqual(self.route("push", code, guide), "scope=docs\n")

    def test_code_that_landed_on_main_meanwhile_is_not_the_pull_requests(self):
        self.git("switch", "-q", "-c", "topic")
        head = self.commit("docs/GUIDE.md")
        self.git("switch", "-q", "main")
        self.assertEqual(self.route("pull_request", self.commit("App/a.swift"), head), "scope=docs\n")

    def test_moving_a_file_out_of_code_is_a_code_change(self):
        self.git("mv", "Sources/MferenceEngine/A.swift", "docs/A.md")
        self.assertEqual(self.route("pull_request", self.base, self.commit("docs/GUIDE.md")), "scope=full\n")

    def test_no_usable_diff_runs_everything(self):
        head = self.commit("docs/GUIDE.md")
        for event, base, tip in (("push", "0" * 40, head), ("push", "", head), ("pull_request", "", ""),
                                 ("push", head, head), ("workflow_dispatch", self.base, head), ("", self.base, head)):
            with self.subTest(event=event, base=base):
                self.assertEqual(self.route(event, base, tip), "scope=full\n")


if __name__ == "__main__":
    unittest.main()
