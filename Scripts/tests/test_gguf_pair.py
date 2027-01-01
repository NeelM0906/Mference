import contextlib
import copy
import hashlib
import io
import itertools
import json
import os
import pathlib
import re
import signal
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import MagicMock, Mock, call, patch

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
import gguf_pair as bench
from server_stream_bench import parse_sse_lines, summarize_stream

MUSE = ("Muse-Glimmer-1.5-30B-Exact-QAD-2.5bpw.gguf", 8_932_520_992,
        "75661a83ca8b5f466451957d69255d402f60f49ba0eec6c62f29532e22808b38")
PICO = ("K2-Horizon-3.7B-Pareto-Q5_K_M.gguf", 3_643_791_776,
        "460f86b87e23f4f2edc2e8d0a8ab757b4c994f4b2f314d29b3ae0db6e6a8854a")
COMPACT_TABLE = ("Qwen4-35B-A3B-PLE-Q1_0.gguf", 2_880_064_704,
                 "a741ec2df23849e89726c7a2bef845ca1b40c3db09e5a192106d5e4f7833926b")


class EngineComparisonTests(unittest.TestCase):
    def test_swap_admission_spans_hashing_and_both_servers(self):
        # Only generated files and host samples. No model or subprocess is launched.
        from types import SimpleNamespace

        with tempfile.TemporaryDirectory() as d:
            root = pathlib.Path(d)
            server = root / "fixture"
            server.write_bytes(b"placeholder")
            server.chmod(0o700)
            resources = root / "Mference_LlamaCpp.bundle/Contents/Resources"
            resources.mkdir(parents=True)
            (resources / "test.metal").write_bytes(b"fixture")
            args = SimpleNamespace(model="gemma", library=root, out=root)
            readings = iter(())

            def command(*parts):
                if parts == ("sysctl", "-n", "vm.swapusage"):
                    return f"used = {next(readings)}M"
                return {
                    ("sw_vers", "-productVersion"): "26.0",
                    ("swift", "--version"): "Apple Swift version 6.2",
                    ("sysctl", "-n", "hw.memsize"): str(32 * 2**30),
                    ("sysctl", "-n", "kern.memorystatus_vm_pressure_level"): "1",
                    ("sysctl", "-n", "machdep.cpu.brand_string"): "Apple M1 Max",
                    ("pmset", "-g", "custom"): "AC Power: lowpowermode 0",
                    ("pmset", "-g", "batt"): "AC Power",
                    ("pmset", "-g", "therm"): "normal",
                    ("uptime",): "fixture",
                    ("system_profiler", "SPDisplaysDataType"): "Chipset Model: Apple M1 Max",
                    ("ps", "-A", "-o", "pid=,pcpu="): "1 0",
                    ("memory_pressure", "-Q"): "free percentage: 80%",
                }[parts]

            with (patch.dict(os.environ, {}, clear=True),
                  patch.object(bench, "cmd", command),
                  patch.object(bench.subprocess, "run", return_value=SimpleNamespace(returncode=1, stdout="")),
                  patch.object(bench.shutil, "disk_usage", return_value=SimpleNamespace(free=64 * 2**30)),
                  patch.object(bench, "check_weights", return_value=[])):
                readings = iter([8, 24.01])
                with self.assertRaisesRegex(RuntimeError, "Swap grew"):
                    bench.preflight(server, copy.copy(args))

                readings = iter([8, 24, 24.01, 24.01])
                left = copy.copy(args)
                info = bench.preflight(server, left)
                self.assertEqual(info["before"]["swap_mb"], 24)
                with self.assertRaisesRegex(RuntimeError, "Swap grew"):
                    bench.preflight(server, left)
                self.assertEqual(info["before_verification"]["swap_mb"], 8)
                self.assertEqual(info["swap_baseline_mb"], 8)

                # A smaller reading tightens the limit, and a new invocation is independent.
                readings = iter([80, 20, 35, 36.01])
                other = copy.copy(args)
                self.assertEqual(bench.preflight(server, other)["swap_baseline_mb"], 20)
                with self.assertRaisesRegex(RuntimeError, "Swap grew"):
                    bench.preflight(server, other)

                # Muse passes on this 32 GiB fixture and stops before any reading below its floor.
                readings = iter([8, 8])
                muse = SimpleNamespace(model="muse", library=root, out=root)
                self.assertEqual(bench.preflight(server, muse)["ram"], 32 * 2**30)
                with (patch.object(bench, "cmd", lambda *parts: str(24 * 2**30) if "hw.memsize" in parts else command(*parts)),
                      self.assertRaisesRegex(RuntimeError, "Insufficient physical RAM")):
                    bench.preflight(server, muse)

    def test_mini_boundaries_use_the_recorded_requests(self):
        requests = bench.mini_boundaries()
        self.assertEqual(list(map(int, requests)), [
            463, 513, 514, 974, 1024, 1025, 1026, 1027, 1029, 1030, 1032, 1033,
            1040, 1041, 1043, 1044, 1055, 1056, 1495, 1537, 1538,
        ])
        # All 21 request bodies sent in the cache-off comparisons.
        digest = hashlib.sha256(json.dumps(requests, sort_keys=True).encode()).hexdigest()
        self.assertEqual(digest, "3448153b429658c7fbad2f74c415547245e4d9cb97a25c89d72a37e725ed0b99")

    def test_mini_boundary_parity_rejects_even_matched_mistakes(self):
        def samples():
            rows = {}
            for n in bench.mini_boundaries():
                row = self.result()
                row["prompt_tokens"] = row["server_timings"]["prompt_n"] = int(n)
                rows[n] = row
            return rows

        a = samples()
        self.assertEqual(bench.boundary_differences(a, samples()), [])
        b = samples()
        b["1026"]["content"] += " "
        self.assertEqual(bench.boundary_differences(a, b), ["1026"])
        for field, bad in [("prompt_tokens", 1025), ("completion_tokens", 384), ("finish_reason", "length"),
                           ("cached_tokens", 1), ("reasoning_chars", 1)]:
            bad_rows = samples()
            row = bad_rows["1026"]
            row[field] = bad
            if field == "prompt_tokens":
                row["server_timings"]["prompt_n"] = bad
            if field == "completion_tokens":
                row["server_timings"]["predicted_n"] = bad
            with self.assertRaises(ValueError, msg=field):
                bench.boundary_differences(bad_rows, bad_rows)
        del a["1026"]
        with self.assertRaises(ValueError):
            bench.boundary_differences(a, a)

    def test_stops_only_the_owned_live_child(self):
        for finished in (True, False):
            child = Mock(spec=subprocess.Popen)
            child.poll.return_value = 0 if finished else None
            child.wait.return_value = 0
            info = {}
            bench.stop_server(child, info)
            self.assertEqual(info, {"exit": 0})
            if finished:
                child.send_signal.assert_not_called()
            else:
                child.send_signal.assert_called_once_with(signal.SIGINT)
            child.terminate.assert_not_called()
            child.kill.assert_not_called()

    def test_timeout_fails_the_run_and_reaps_its_child(self):
        for attempts in (1, 2):
            child = Mock(spec=subprocess.Popen)
            child.poll.return_value = None
            child.wait.side_effect = [subprocess.TimeoutExpired("owned", 20)] * attempts + [-15]
            info = {"error": "previous failure"}
            bench.stop_server(child, info)
            self.assertEqual(info["error"], "previous failure")
            self.assertEqual(info["exit"], -15)
            self.assertIn("SIGINT", info["shutdown_error"])
            child.send_signal.assert_called_once_with(signal.SIGINT)
            child.terminate.assert_called_once_with()
            self.assertEqual(child.kill.call_count, attempts - 1)
            self.assertEqual(child.wait.call_args_list, [call(timeout=20)] * min(attempts + 1, 2)
                             + ([call()] if attempts == 2 else []))

    def test_gguf_policy_is_shared_between_launch_and_discovery(self):
        for family in ("gemma", "mini", "pico", "muse"):
            self.assertEqual(bench.gguf_options(family, False), (["--max-context", "8192"], 8192))
            self.assertEqual(bench.gguf_options(family, True), (["--app-gguf"], 32768))
        for enable in (False, True):
            self.assertEqual(bench.gguf_options("swift", enable), (["--app-gguf"], 32768))

    def test_inputs_frozen_in_both_orders(self):
        plan = list(bench.schedule(4))
        self.assertEqual(plan, [(1, "control"), (1, "candidate"),
                                (2, "candidate"), (2, "control"),
                                (3, "control"), (3, "candidate"),
                                (4, "candidate"), (4, "control")])
        for name in ("mail", "meeting", "files", "document", "chat"):
            messages = bench.workload(name)
            self.assertEqual(messages, bench.workload(name))
            self.assertEqual(messages[0]["role"], "user")
            self.assertGreater(len(messages[0]["content"]), 160)
        self.assertGreater(len(bench.workload("files")[0]["content"]), 10000)

    def test_seeded_preset_uses_full_default_sampler(self):
        self.assertEqual(bench.sampling("greedy"), {"temperature": 0})
        self.assertEqual(bench.sampling("default"), {
            "temperature": 0.8, "seed": 2847, "top_k": 40, "top_p": 0.95, "min_p": 0.05,
        })
        with self.assertRaises(ValueError):
            bench.sampling("custom")

    def test_product_pins_and_unsupported_model(self):
        for model, count in [("gemma", 1), ("mini", 1), ("swift", 3), ("pico", 1)]:
            parts = bench.pins(model)
            self.assertEqual(len(parts), count)
            self.assertTrue(all(len(sha) == 64 and size > 1 << 30 for _, size, sha in parts))
        with self.assertRaises(KeyError):
            bench.pins("old-small-model")
        self.assertEqual(bench.pins("swift")[2], COMPACT_TABLE)

    def test_muse_and_pico_selectors(self):
        self.assertEqual(bench.MODELS["muse"], ("muse-glimmer-1.5-30b-exact-qad-2.5bpw", ["museGlimmerExactQAD"], 32, "low"))
        self.assertEqual(bench.MODELS["pico"], ("k2-horizon-3.7b-pareto-q5_k_m", ["k2HorizonPareto"], 8, "template"))
        self.assertEqual(bench.pins("pico"), [PICO])
        self.assertEqual(bench.pins("muse"), [MUSE])

    @unittest.skipUnless(sys.platform == "darwin", "macOS memory accounting")
    def test_server_footprint_reports_a_lifetime_peak(self):
        usage = bench.footprint(os.getpid())
        self.assertGreater(usage["physical_bytes"], 0)
        self.assertGreaterEqual(usage["disk_read_bytes"], 0)
        self.assertGreaterEqual(usage["peak_physical_bytes"], usage["physical_bytes"])

    def test_external_cpu_load_excludes_only_the_server(self):
        sample = "  11    0.0\n 12 120.7\n  125 82.1\n"
        self.assertAlmostEqual(bench.external_cpu(sample, 12), 82.1)
        self.assertAlmostEqual(bench.external_cpu(sample, None), 202.8)
        for bad in ("", "not two numbers", "81 nan", "1 -2"):
            with self.assertRaises(ValueError):
                bench.external_cpu(bad, 12)

    def test_cannot_launch_over_existing_server(self):
        bench.check_pids([], None)
        bench.check_pids([4829], 4829)
        for pids, ours in [([11], None), ([], 143), ([99], 123), ([12, 9], 9)]:
            with self.assertRaises(RuntimeError):
                bench.check_pids(pids, ours)

    def test_fail_closed_for_missing_or_expanded_inputs(self):
        with tempfile.TemporaryDirectory() as root:
            with self.assertRaises((RuntimeError, FileNotFoundError)):
                bench.check_weights(pathlib.Path(root), "gemma")
            (pathlib.Path(root) / bench.pins("gemma")[0][0]).write_bytes(b"not the model")
            with self.assertRaises(RuntimeError):
                bench.check_weights(pathlib.Path(root), "gemma")

    def test_swift_verifies_the_table_the_engine_loads(self):
        good = {"main": b"main weights", "original": b"original table", "compact": b"compact"}
        files = [(name, len(data), hashlib.sha256(data).hexdigest()) for name, data in good.items()]
        main, original, compact = files
        corrupt = {name: bytes(len(data)) for name, data in good.items()}
        cases = [
            ("compact only", dict(original=None), [main, compact]),
            ("original only", dict(compact=None), [main, original]),
            ("both", {}, [main, original]),
            ("both, unused compact corrupt", dict(compact=corrupt["compact"]), [main, original]),
            ("both, original wrong size", dict(original=b"short"), None),
            ("both, original corrupt", dict(original=corrupt["original"]), None),
            ("compact corrupt", dict(original=None, compact=corrupt["compact"]), None),
            ("compact wrong size", dict(original=None, compact=b"short"), None),
            ("main corrupt", dict(main=corrupt["main"]), None),
            ("original wrong size, no compact", dict(original=b"short", compact=None), None),
            ("no table", dict(original=None, compact=None), None),
            ("no main", dict(main=None), None),
        ]
        for label, changes, expected in cases:
            with (self.subTest(label), tempfile.TemporaryDirectory() as d,
                  patch.object(bench, "pins", return_value=files)):
                root = pathlib.Path(d)
                for name, data in {**good, **changes}.items():
                    if data is not None:
                        (root / name).write_bytes(data)
                if expected:
                    self.assertEqual(bench.check_weights(root, "swift"), expected)
                else:
                    with self.assertRaises((RuntimeError, FileNotFoundError)):
                        bench.check_weights(root, "swift")
        with tempfile.TemporaryDirectory() as d, patch.object(bench, "pins", return_value=files):
            root = pathlib.Path(d)
            for file in (main, compact):
                (root / file[0]).write_bytes(good[file[0]])
            (root / original[0]).symlink_to("missing")
            self.assertEqual(bench.check_weights(root, "swift"), [main, compact])

    @staticmethod
    def result():
        return {
            "content": "Synthetic reply", "reasoning_chars": 0, "finish_reason": "stop",
            "reasoning_sha256": None, "reasoning_tokens": 0, "visible_tokens": 83, "tool_calls": [],
            "cached_tokens": 0, "prompt_tokens": 123, "completion_tokens": 83,
            "ttft_s": 2.2, "visible_s": 2.2, "tool_call_s": None, "total_s": 5.5,
            "server_timings": {"prompt_n": 123, "cache_n": 0, "predicted_n": 83,
                               "prompt_ms": 2000, "predicted_ms": 3000},
        }

    def test_no_cached_prefix_or_invalid_timers(self):
        bench.check_sample(self.result())
        for key, value in [("cache_n", 1), ("prompt_n", 122), ("predicted_n", 3),
                           ("prompt_ms", 0), ("predicted_ms", float("nan"))]:
            row = self.result()
            row["server_timings"][key] = value
            with self.assertRaises(ValueError):
                bench.check_sample(row)

    def test_complete_run_rejects_matching_truncation_and_keeps_warmup_short(self):
        sample = dict(self.result(), finish_reason="length")
        bench.check_sample(sample)
        with self.assertRaisesRegex(ValueError, "truncated"):
            bench.check_sample(sample, complete=True)
        bench.check_sample(dict(sample, finish_reason="stop"), complete=True)
        cases = ["chat", "meeting", "document"]
        full = bench.requests_for("gemma", cases, "default", complete=True)
        short = bench.requests_for("gemma", cases, "default", complete=False)
        self.assertEqual(list(full), ["warmup", *cases])
        self.assertEqual(full["warmup"]["max_tokens"], 16)
        for case in cases:
            self.assertEqual(full[case]["max_tokens"], 2048)
            self.assertEqual(short[case]["max_tokens"], bench.CASES[case])
            self.assertEqual(full[case], dict(short[case], max_tokens=2048))
            self.assertEqual(full[case]["messages"], bench.workload(case))
            self.assertEqual(full[case]["seed"], 2847)
        self.assertEqual(full["warmup"], short["warmup"])

    def test_reasoning_effort_changes_only_the_models_that_need_it(self):
        for model in ("gemma", "mini", "swift"):
            self.assertEqual({r["reasoning_effort"] for r in bench.requests_for(
                model, ["chat"], "greedy", complete=True).values()}, {"none"})
        low = bench.requests_for("muse", ["chat"], "default", complete=True)
        self.assertEqual((low["chat"]["reasoning_effort"], low["chat"]["max_tokens"]), ("low", 2048))
        self.assertNotIn("reasoning_effort", bench.requests_for("pico", ["chat"], "greedy", complete=True)["chat"])
        # The model's own default is only measured when the field is absent.
        template = bench.requests_for("muse", ["chat"], "default", complete=True, effort="template")
        self.assertEqual(template["chat"]["max_tokens"], 4096)
        for name, body in template.items():
            self.assertNotIn("reasoning_effort", body)
            self.assertEqual(dict(body, reasoning_effort="low", max_tokens=low[name]["max_tokens"]), low[name])

    def test_only_a_capped_warmup_may_end_inside_its_reasoning(self):
        hidden = dict(self.result(), content="", visible_s=None, finish_reason="length",
                      reasoning_chars=45, reasoning_sha256="a" * 64)
        bench.check_sample(hidden, hidden_only=True)
        for row, options in [(hidden, {}), (hidden, {"complete": True}), (dict(hidden, content=" \n"), {}),
                             (dict(hidden, finish_reason="stop"), {"hidden_only": True}),
                             (dict(hidden, reasoning_chars=0), {"hidden_only": True}),
                             (dict(hidden, cached_tokens=1), {"hidden_only": True})]:
            with self.assertRaises(ValueError, msg=options):
                bench.check_sample(row, **options)

    def test_hidden_output_must_match_within_and_across_rounds(self):
        def pair(control, candidate):
            rows = [dict(self.result(), reasoning_chars=9, reasoning_sha256=digest * 64) for digest in (control, candidate)]
            return bench.compare({"control": {"mail": rows[0]}, "candidate": {"mail": rows[1]}}, hidden=True)
        good = pair("a", "a")
        self.assertEqual(good["by_case"]["mail"]["reasoning_sha256"], "a" * 64)
        self.assertEqual(bench.summarize([good, good])["visible"]["median_ratio"], 1.0)
        # The visible text and every count agree, so only the digest can tell these apart.
        bad = pair("a", "b")
        self.assertEqual((bad["exact"], bad["by_case"]["mail"]["differs"], bad["visible"]),
                         (False, ["reasoning_sha256"], None))
        with self.assertRaisesRegex(ValueError, "across rounds"):
            bench.summarize([good, pair("b", "b")])
        # A model asked not to reason still fails when both sides reason alike.
        row = dict(self.result(), reasoning_chars=9, reasoning_sha256="a" * 64)
        self.assertEqual(bench.mismatches(row, row), ["reasoning_chars"])
        self.assertEqual(bench.mismatches(row, row, hidden=True), [])

    def test_per_stream_token_counts_must_match_within_and_across_rounds(self):
        def row(reasoning_tokens, visible_tokens, *, hidden=True, omit=()):
            item = dict(self.result(), reasoning_tokens=reasoning_tokens, visible_tokens=visible_tokens)
            if hidden:
                item.update(reasoning_chars=9, reasoning_sha256="a" * 64)
            for key in omit:
                del item[key]
            return item

        def pair(left, right, *, hidden=True):
            return bench.compare({"control": {"mail": left}, "candidate": {"mail": right}}, hidden=hidden)

        # Matching reasoning and visible counts succeed and are carried into summary receipts.
        good = pair(row(6, 9), row(6, 9))
        self.assertTrue(good["exact"])
        self.assertEqual((good["by_case"]["mail"]["reasoning_tokens"], good["by_case"]["mail"]["visible_tokens"]), (6, 9))
        summary = bench.summarize([good, good])
        self.assertEqual((summary["by_case"]["mail"]["reasoning_tokens"], summary["by_case"]["mail"]["visible_tokens"]), (6, 9))

        # Differing per-stream counts fail exact comparison even with identical text, digest and total tokens.
        for candidate, expected in [
            (row(5, 9), ["reasoning_tokens"]),
            (row(6, 8), ["visible_tokens"]),
            (row(5, 8), ["reasoning_tokens", "visible_tokens"]),
            (row(None, 9), ["reasoning_tokens"]),
            (row(6, None), ["visible_tokens"]),
            (row(6, 9, omit=("visible_tokens",)), ["visible_tokens"]),
        ]:
            bad = pair(row(6, 9), candidate)
            self.assertEqual((bad["exact"], bad["by_case"]["mail"]["differs"], bad["visible"]), (False, expected, None))

        # A shift between rounds fails summary even when each round matches internally.
        for other in (row(5, 9), row(6, 8), row(6, None), row(None, 9)):
            with self.assertRaisesRegex(ValueError, "across rounds"):
                bench.summarize([good, pair(other, other)])

        # Unavailable counts (null or omitted) match when both sides and all rounds agree.
        for counts, omit in [((6, None), ()), ((None, None), ()), ((None, None), ("reasoning_tokens", "visible_tokens"))]:
            matched = pair(row(*counts, omit=omit), row(*counts, omit=omit))
            self.assertTrue(matched["exact"])
            pooled = bench.summarize([matched, matched])
            self.assertEqual((pooled["by_case"]["mail"]["reasoning_tokens"], pooled["by_case"]["mail"]["visible_tokens"]), counts)

        # Prior non-reasoning families keep matching when counts agree or are null, and fail on drift.
        prior_exact = pair(row(0, 83, hidden=False), row(0, 83, hidden=False), hidden=False)
        prior_null = pair(row(None, None, hidden=False), row(None, None, hidden=False), hidden=False)
        for matched, counts in ((prior_exact, (0, 83)), (prior_null, (None, None))):
            self.assertTrue(matched["exact"])
            pooled = bench.summarize([matched, matched])
            self.assertEqual((pooled["by_case"]["mail"]["reasoning_tokens"], pooled["by_case"]["mail"]["visible_tokens"]), counts)
        for candidate, expected in [
            (row(0, 82, hidden=False), ["visible_tokens"]),
            (row(0, None, hidden=False), ["visible_tokens"]),
            (row(1, 83, hidden=False), ["reasoning_tokens"]),
            (row(None, 83, hidden=False), ["reasoning_tokens"]),
        ]:
            bad = pair(row(0, 83, hidden=False), candidate, hidden=False)
            self.assertEqual((bad["exact"], bad["by_case"]["mail"]["differs"]), (False, expected))

        # MiniCPM5 boundary parity also flags per-stream visible token drift.
        a = {n: dict(self.result(), prompt_tokens=int(n),
                     server_timings=dict(self.result()["server_timings"], prompt_n=int(n)))
             for n in bench.mini_boundaries()}
        b = copy.deepcopy(a)
        b["1026"]["visible_tokens"] = 82
        self.assertEqual(bench.boundary_differences(a, b), ["1026"])

    def test_reused_tokens_need_a_reuse_run_and_earn_no_prefill_rate(self):
        row = self.result()
        row["cached_tokens"] = row["server_timings"]["cache_n"] = 100
        row["server_timings"]["prompt_n"] = 23
        bench.check_counts(row, reuse=True)
        for bad in (dict(prompt_n=123), dict(cache_n=0), dict(prompt_n=0)):
            with self.assertRaises(ValueError, msg=bad):
                bench.check_counts(dict(row, server_timings=dict(row["server_timings"], **bad)), reuse=True)
        with self.assertRaises(ValueError):
            bench.check_counts(row)
        pair = bench.compare({"control": {"turn": row}, "candidate": {"turn": row}},
                             check=lambda row: bench.check_counts(row, reuse=True))
        prefill = bench.summarize([pair])["by_case"]["turn"]["prefill"]
        self.assertEqual((prefill["unit"], prefill["control"]), ("ms", 2000))
        fresh = self.result()
        self.assertEqual(bench.mismatches(row, fresh), ["cached_tokens"])

    def test_different_answers_counts_and_early_stops_are_reported(self):
        for change in ({"content": "Other"}, {"finish_reason": "length"},
                       {"reasoning_chars": 1}, {"completion_tokens": 82}, {"tool_calls": [{"name": "x", "arguments": {}}]}):
            a = self.result()
            b = dict(a, **change)
            self.assertFalse(bench.same_work(a, b), change)

    def test_mixed_releases_and_changed_answers_cannot_be_pooled(self):
        info = {"server": "a", "kernels": {"default.metallib": "aaa"},
                "weights": ["pinned"], "chip": "Apple M1 Max", "macOS": "27", "ram": 32, "gpu": ["24"]}
        state = {}
        bench.check_build(state, "candidate", info)
        with self.assertRaises(ValueError):
            bench.check_build(state, "control", info)
        control = dict(info, kernels={"default.metallib": "bbb"})
        bench.check_build(state, "control", control)
        bench.check_build(state, "candidate", info)
        for bad in [dict(info, server="c"), dict(info, weights=["other"]), dict(info, chip="Apple M4")]:
            with self.assertRaises(ValueError):
                bench.check_build(state, "candidate", bad)
        row = self.result()
        good = bench.compare({"control": {"mail": row}, "candidate": {"mail": row}})
        other = dict(row, content="Different in round 2")
        different = bench.compare({"control": {"mail": other}, "candidate": {"mail": other}})
        with self.assertRaises(ValueError):
            bench.summarize([good, different])
        with self.assertRaises(ValueError):
            bench.summarize([good, dict(good, exact=False)])

    def test_summary_uses_paired_speedups_and_flags_truncated_cases(self):
        def paired(speed):
            row = dict(self.result(), finish_reason="length")
            candidate = copy.deepcopy(row)
            candidate["server_timings"]["prompt_ms"] /= speed
            return bench.compare({"control": {"document": row}, "candidate": {"document": candidate}})
        stats = bench.summarize([paired(1.5), paired(1.0), paired(1.3), paired(1.4)])
        self.assertAlmostEqual(stats["prefill"]["median_ratio"], 1.35)
        self.assertEqual(stats["prefill"]["min_ratio"], 1.0)
        self.assertEqual(stats["prefill"]["max_ratio"], 1.5)
        self.assertEqual(stats["prefill"]["control"], 61.5)
        self.assertAlmostEqual(stats["by_case"]["document"]["prefill"]["candidate"], 61.5 * 1.35)
        self.assertEqual(stats["by_case"]["document"]["finish_reason"], "length")
        self.assertEqual(stats["by_case"]["document"]["completion_tokens"], 83)

    def test_ratio_from_matched_times_shows_both_phases(self):
        control = self.result()
        candidate = copy.deepcopy(control)
        candidate["server_timings"].update(prompt_ms=1500, predicted_ms=2500)
        measured = bench.compare({"control": {"mail": control}, "candidate": {"mail": candidate}})
        self.assertTrue(measured["exact"])
        self.assertAlmostEqual(measured["prefill"], 4 / 3)
        self.assertAlmostEqual(measured["decode"], 1.2)
        self.assertEqual(measured["by_case"]["mail"]["wall"], 1.0)
        candidate["content"] = "Other"
        mismatched = bench.compare({"control": {"mail": control}, "candidate": {"mail": candidate}})
        self.assertFalse(mismatched["exact"])
        self.assertIsNone(mismatched["decode"])
        with self.assertRaises(ValueError):
            bench.compare({"control": {"mail": control}, "candidate": {}})


class ToolTurnTests(unittest.TestCase):
    def test_fixture_is_frozen_and_can_be_satisfied(self):
        requests, turns = bench.tool_turns("muse", "greedy", "low")
        self.assertEqual(list(requests), ["warmup", *turns])
        self.assertEqual(list(turns), [f"{size}-{name}-{step}" for size in ("2k", "4k")
                                       for name in ("files", "calendar") for step in ("call", "answer")])
        digest = hashlib.sha256(json.dumps([requests, turns], sort_keys=True).encode()).hexdigest()
        self.assertEqual(digest, "6a2636b73084449476deb8736926b20ad66b78f11b7812b07f4a54ba3ebbe8b3")
        for name, turn in turns.items():
            tools = {t["function"]["name"]: t["function"]["parameters"] for t in requests[name]["tools"]}
            self.assertEqual(len(tools), {"2k": 10, "4k": 20}[name[:2]])
            for tool, schema in tools.items():
                # What the server's validator and Pico's template accept.
                self.assertRegex(tool, r"^[A-Za-z0-9_]{1,64}$")
                self.assertEqual((schema["type"], schema["required"]), ("object", list(schema["properties"])))
            if "call" in turn:
                arguments = turn["call"]["arguments"]
                self.assertEqual(list(arguments), tools[turn["call"]["name"]]["required"])
                self.assertEqual(len(arguments), 1 if "files" in name else 4)
            else:
                self.assertTrue(all(re.search(fact, turn["result"]) for fact in turn["answer"]))
        # Nothing but the template's own preamble can be shared between the two sizes.
        small, large = (requests[f"{size}-files-call"] for size in ("2k", "4k"))
        self.assertNotEqual(*(r["messages"][0]["content"].split("\n")[0] for r in (small, large)))
        self.assertNotEqual(*(r["tools"][0] for r in (small, large)))
        self.assertEqual(large["tools"][-10:], small["tools"])

    def test_calls_and_answers_are_scored(self):
        _, turns = bench.tool_turns("muse", "greedy", "low")
        row = EngineComparisonTests.result()
        expected = turns["2k-calendar-call"]["call"]
        good = dict(row, content="", finish_reason="tool_calls", tool_calls=[expected])
        bench.check_turn(good, turns["2k-calendar-call"])
        wrong = dict(expected, arguments=dict(expected["arguments"], window_end="2027-01-08T14:00"))
        extra = dict(expected, arguments=dict(expected["arguments"], text="lunch"))
        for change in (dict(tool_calls=[wrong]), dict(tool_calls=[extra]), dict(tool_calls=[expected] * 2), dict(tool_calls=[]),
                       dict(tool_calls=[dict(expected, name="search_files")]), dict(finish_reason="length")):
            with self.assertRaises(ValueError, msg=change):
                bench.check_turn(dict(good, **change), turns["2k-calendar-call"])
        good = dict(row, content="The kiln inspection, in the Cedar Room.")
        bench.check_turn(good, turns["2k-calendar-answer"])
        for change in (dict(content="Nothing overlaps."), dict(finish_reason="length"), dict(tool_calls=[expected])):
            with self.assertRaises(ValueError, msg=change):
                bench.check_turn(dict(good, **change), turns["2k-calendar-answer"])


class ScriptedRunTests(unittest.TestCase):
    """Drive main() with replies in the server's wire format. No process, socket, model or network."""
    THOUGHT = "A private line of reasoning"

    def reply(self, side, body, reuse):
        """The deltas, finish reason and cached tokens for one request."""
        thought = {"reasoning_content": self.THOUGHT}
        if body["max_tokens"] == 16:
            return [thought], "length", 0
        if body["messages"][-1]["role"] == "tool":
            answer = "Priya Nair, 48,250 euros. Kiln inspection, Cedar Room."
            return [thought, {"content": "\n"}, {"content": answer}], "stop", 90 if reuse else 0
        if "tools" not in body:
            return [thought, {"content": "A visible answer"}], "stop", 0
        name = "files" if "Search my files" in body["messages"][-1]["content"] else "calendar"
        call = bench.tool_turns("muse", "greedy", "low")[1][f"2k-{name}-call"]["call"]
        text = json.dumps(call["arguments"])
        first = {"index": 0, "id": f"call_{side}", "type": "function", "function": {"name": call["name"], "arguments": text[:9]}}
        rest = {"index": 0, "function": {"arguments": text[9:]}}
        return [thought, {"tool_calls": [first]}, {"tool_calls": [rest]}], "tool_calls", 4 if reuse else 0

    def stream(self, side, body, reuse, reply, hidden, details=None):
        """Frame a reply as HTTPServer.swift does. The candidate's clock runs at half the control's."""
        deltas, finish, cached = reply(side, body, reuse)
        chunks = [{"choices": [{"index": 0, "delta": delta, "finish_reason": None}]} for delta in ({"role": "assistant"}, *deltas)]
        chunks.append({"choices": [{"index": 0, "delta": {}, "finish_reason": finish}]})
        usage = {"prompt_tokens": 100, "completion_tokens": 20, "total_tokens": 120,
                 "prompt_tokens_details": {"cached_tokens": cached}}
        token_details = {"reasoning_tokens": 6, "visible_tokens": 9} if details is None else details(side, body)
        if token_details is not None:
            usage["completion_tokens_details"] = token_details
        chunks.append({"choices": [], "usage": usage,
                       "timings": {"prompt_n": 100 - cached, "cache_n": cached, "prompt_ms": 900.0, "prompt_per_second": 110.0,
                                   "predicted_n": 20, "predicted_ms": 1800.0, "predicted_per_second": 11.0}})
        lines = [b": ping\n", b"\n"]
        for chunk in chunks:
            lines += [b"data: " + json.dumps(chunk).encode() + b"\n", b"\n"]
        clock = itertools.count(1, 1 if side == "control" else 0.5)
        return summarize_stream(parse_sse_lines([*lines, b"data: [DONE]\n"]), 0.0, lambda: next(clock), hidden)

    def run_main(self, *flags, reply=None, details=None):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        root = pathlib.Path(temporary.name)
        self.out, self.launches, self.sent = root / "out", [], []
        child = Mock(spec=subprocess.Popen, pid=4829)
        child.poll.return_value, child.wait.return_value = None, 0

        def launch(argv, **_):
            self.launches.append(argv)
            return child

        def stream(host, port, body, timeout, hidden=None):
            argv = self.launches[-1]
            side = pathlib.Path(argv[0]).parent.name
            self.sent.append(body)
            return self.stream(side, body, argv[-1] != "off", reply or self.reply, hidden, details)

        def preflight(server, args):
            return dict(macOS="27", chip="M1 Max", ram=32, gpu=[], weights=[], server=str(server), kernels={}, swap_baseline_mb=0)

        argv = ["gguf_pair.py", "--control", str(root / "control"), "--candidate", str(root / "candidate"),
                "--out", str(self.out), *flags]
        printed = io.StringIO()
        with contextlib.ExitStack() as patches:
            for name, value in dict(preflight=preflight, stream_completion=stream, wait_ready=Mock(), cmd=Mock(return_value=""),
                                    conditions=Mock(return_value={}), footprint=Mock(return_value={})).items():
                patches.enter_context(patch.object(bench, name, value))
            patches.enter_context(patch.object(sys, "argv", argv))
            patches.enter_context(patch.object(bench.subprocess, "Popen", launch))
            patches.enter_context(patch.object(bench.socket, "socket", MagicMock()))
            patches.enter_context(contextlib.redirect_stdout(printed))
            patches.enter_context(contextlib.redirect_stderr(printed))
            patches.callback(lambda: setattr(self, "printed", printed.getvalue()))
            bench.main()

    def saved(self, name):
        return json.loads((self.out / name).read_text())

    def assert_no_reasoning_in_receipts(self):
        texts = [path.read_text() for path in self.out.rglob("*") if path.is_file()]
        self.assertGreater(len(texts), 6)
        for text in (self.printed, *texts):
            self.assertNotIn(self.THOUGHT, text)

    def test_muse_pair_survives_a_hidden_warmup_and_reports_visible_time(self):
        self.run_main("--model", "muse", "--complete", "--rounds", "2", "--cases", "chat", "mail")
        self.assertEqual([pathlib.Path(argv[0]).parent.name for argv in self.launches],
                         ["control", "candidate", "candidate", "control"])
        for argv in self.launches:
            self.assertEqual(argv[-4:], ["--max-context", "8192", "--prompt-cache-mode", "off"])
        self.assertEqual({body["reasoning_effort"] for body in self.sent}, {"low"})
        warmup = self.saved("1-control/warmup.json")
        self.assertEqual((warmup["content"], warmup["visible_s"], warmup["finish_reason"]), ("", None, "length"))
        report, invocation = self.saved("report.json"), self.saved("invocation.json")
        self.assertEqual(report["by_case"]["chat"]["reasoning_sha256"], hashlib.sha256(self.THOUGHT.encode()).hexdigest())
        self.assertEqual((report["by_case"]["chat"]["reasoning_tokens"], report["by_case"]["chat"]["visible_tokens"]), (6, 9))
        # Two cases, each with its first hidden delta at 2 s and its first text at 3 s.
        self.assertEqual((report["ttft"]["control"], report["visible"]["control"]), (4, 6))
        self.assertEqual(report["visible"]["median_ratio"], 6 / 4)
        self.assertEqual((report["rounds"], report["prefill"]["unit"]), (2, "tokens/s"))
        self.assertEqual(set(self.saved("median.json")), {"prefill", "decode", "ttft", "visible", "wall"})
        self.assertEqual((invocation["reasoning_effort"], invocation["prompt_cache"]), ("low", "off"))
        self.assert_no_reasoning_in_receipts()

    def test_template_default_sends_no_effort(self):
        self.run_main("--model", "muse", "--complete", "--rounds", "1", "--cases", "chat", "--reasoning-effort", "template")
        self.assertTrue(self.sent and not any("reasoning_effort" in body for body in self.sent))
        self.assertEqual(self.saved("invocation.json")["reasoning_effort"], "template")

    def test_unusable_or_different_replies_stop_the_run(self):
        flags = ("--model", "muse", "--complete", "--rounds", "1", "--cases", "chat")
        thought = {"reasoning_content": self.THOUGHT}

        def answering(deltas, finish="stop"):
            return lambda side, body, reuse: (self.reply(side, body, reuse) if body["max_tokens"] == 16
                                              else (deltas(side), finish, 0))
        # The last two are Muse's message header and Pico's reasoning when sent at low effort.
        for text, finish, message in [(" ", "stop", "visible answer"), ("Cut", "length", "truncated"),
                                      ("<|start|>assistant to=self", "stop", "markup"),
                                      ("Let me think.</ifm|think_faster>Done.", "stop", "markup")]:
            with self.subTest(text=text):
                with self.assertRaisesRegex(ValueError, message):
                    self.run_main(*flags, reply=answering(lambda side: [thought, {"content": text}], finish))
                self.assertIn(message, self.saved("1-control/setup.json")["error"])
                self.assertEqual(len(self.launches), 1)
        # The same length and the same visible text. Only the hidden digest differs.
        with self.assertRaisesRegex(SystemExit, "reasoning_sha256"):
            self.run_main(*flags, reply=answering(lambda side: [{"reasoning_content": side[:3]}, {"content": "Same"}]))
        self.assertFalse((self.out / "report.json").exists())

    def test_stream_token_breakdown_differences_and_nulls_end_to_end(self):
        flags = ("--model", "muse", "--complete", "--rounds", "1", "--cases", "chat")
        # Same visible text, reasoning digest and completion_tokens; only per-stream breakdown differs.
        for label, details in [
            ("reasoning_tokens", lambda side, body: {"reasoning_tokens": 6 if side == "control" else 5, "visible_tokens": 9}),
            ("visible_tokens", lambda side, body: {"reasoning_tokens": 6, "visible_tokens": 9} if side == "control" else {"reasoning_tokens": 6}),
        ]:
            with self.subTest(label=label):
                with self.assertRaisesRegex(SystemExit, label):
                    self.run_main(*flags, details=details)
                self.assertFalse((self.out / "report.json").exists())

        # Round 2 changes visible_tokens identically on both sides; summarize must reject it.
        with self.assertRaisesRegex(ValueError, "across rounds"):
            self.run_main("--model", "muse", "--complete", "--rounds", "2", "--cases", "chat",
                          details=lambda side, body: {"reasoning_tokens": 6, "visible_tokens": 9 if len(self.launches) <= 2 else 8})
        self.assertFalse((self.out / "report.json").exists())

        # Partial null (visible_tokens omitted on both sides across rounds) succeeds.
        self.run_main("--model", "muse", "--complete", "--rounds", "2", "--cases", "chat",
                      details=lambda side, body: {"reasoning_tokens": 6})
        muse_chat = self.saved("report.json")["by_case"]["chat"]
        self.assertEqual((muse_chat["reasoning_tokens"], muse_chat["visible_tokens"]), (6, None))

        # Prior family (Gemma, no reasoning) with unavailable breakdown counts (null) succeeds across rounds.
        plain = lambda side, body, reuse: ([{"content": "A visible answer"}], "stop", 0)
        self.run_main("--model", "gemma", "--rounds", "2", "--cases", "chat", reply=plain,
                      details=lambda side, body: None)
        gemma_chat = self.saved("report.json")["by_case"]["chat"]
        self.assertEqual((gemma_chat["reasoning_tokens"], gemma_chat["visible_tokens"]), (None, None))

    def test_cached_tool_turns_replay_the_models_own_turn(self):
        self.run_main("--model", "muse", "--tool-turns", "cached", "--rounds", "2")
        for argv in self.launches:
            self.assertEqual(argv[-2:], ["--prompt-cache-mode", "single-prefix"])
        call_body, answer_body = self.sent[1:3]
        self.assertEqual(answer_body["messages"][:2], call_body["messages"])
        assistant, tool = answer_body["messages"][2:]
        called = assistant["tool_calls"][0]
        self.assertEqual((assistant["reasoning_content"], called["id"], tool["tool_call_id"]), (self.THOUGHT, "call_1", "call_1"))
        self.assertEqual(json.loads(called["function"]["arguments"]), {"query": "harbor budget 2027"})
        # Sorting would put window_end first and could spoil a reuse the engine earned.
        calendar = self.sent[4]["messages"][2]["tool_calls"][0]["function"]["arguments"]
        self.assertEqual(list(json.loads(calendar)), ["from", "to", "window_start", "window_end"])
        saved = self.saved("1-control/2k-files-answer-request.json")["messages"][2]
        self.assertEqual(saved["reasoning_content"], "sha256:" + hashlib.sha256(self.THOUGHT.encode()).hexdigest())
        # The server's call IDs differ by side, yet all four processes received the same nine requests.
        self.assertEqual(len(self.sent), 36)
        self.assertTrue(all(self.sent[i:i + 9] == self.sent[:9] for i in range(0, 36, 9)))
        report = self.saved("tool-turns.json")
        self.assertEqual((report["mode"], report["rounds"], len(report["turns"])), ("cached", 2, 8))
        call_turn, answer_turn = (report["turns"][f"4k-calendar-{step}"] for step in ("call", "answer"))
        self.assertEqual((call_turn["cached_tokens"], answer_turn["cached_tokens"], answer_turn["prefill"]["unit"]), (4, 90, "ms"))
        # A call counts once its last fragment is in, an answer at its first non-blank text.
        self.assertEqual((call_turn["visible"]["control"], answer_turn["visible"]["control"]), (4, 4))
        self.assertEqual(set(self.saved("pairs.json")[0]), {"exact", "by_case"})
        self.assertFalse((self.out / "report.json").exists() or (self.out / "median.json").exists())
        self.assert_no_reasoning_in_receipts()

    def test_fresh_tool_turns_reject_reuse_and_wrong_calls(self):
        self.run_main("--model", "pico", "--tool-turns", "fresh", "--rounds", "1")
        turns = self.saved("tool-turns.json")["turns"]
        self.assertEqual({(turn["cached_tokens"], turn["prefill"]["unit"]) for turn in turns.values()}, {(0, "tokens/s")})
        with self.assertRaisesRegex(ValueError, "cached tokens"):
            self.run_main("--model", "muse", "--tool-turns", "fresh", reply=lambda side, body, reuse: self.reply(side, body, True))
        with self.assertRaisesRegex(ValueError, "search_files"):
            self.run_main("--model", "gemma", "--tool-turns", "fresh",
                          reply=lambda side, body, reuse: ([{"content": "I found nothing."}], "stop", 0))

    def test_unsupported_combinations_stop_before_any_launch(self):
        boundaries = ("--model", "mini", "--app-gguf", "--complete", "--rounds", "1", "--mini-boundaries")
        for flags, message in [(("--model", "muse", "--complete", "--reasoning-effort", "none"), "cannot turn reasoning off"),
                               (("--model", "pico", "--complete", "--reasoning-effort", "none"), "cannot turn reasoning off"),
                               (("--model", "muse"), "Add --complete"),
                               (("--model", "gemma", "--reasoning-effort", "low"), "Add --complete"),
                               (("--model", "muse", "--tool-turns", "cached", "--cases", "chat"), "Omit --cases"),
                               ((*boundaries, "--tool-turns", "fresh"), "Boundary checks"),
                               ((*boundaries, "--reasoning-effort", "low"), "Boundary checks")]:
            with self.subTest(flags=flags):
                with self.assertRaises(SystemExit):
                    self.run_main(*flags)
                self.assertIn(message, self.printed)
                self.assertEqual((self.launches, self.out.exists()), ([], False))


if __name__ == "__main__":
    unittest.main()
