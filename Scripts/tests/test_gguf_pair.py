import copy
import hashlib
import json
import os
import pathlib
import signal
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import Mock, call

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
import gguf_pair as bench


class EngineComparisonTests(unittest.TestCase):
    def test_swap_admission_spans_hashing_and_both_servers(self):
        # Only generated files and host samples. No model or subprocess is launched.
        from types import SimpleNamespace
        from unittest.mock import patch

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
        for family in ("gemma", "mini"):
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
        for model, count in [("gemma", 1), ("mini", 1), ("swift", 2)]:
            parts = bench.pins(model)
            self.assertEqual(len(parts), count)
            self.assertTrue(all(len(sha) == 64 and size > 1 << 30 for _, size, sha in parts))
        with self.assertRaises(KeyError):
            bench.pins("old-small-model")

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

    @staticmethod
    def result():
        return {
            "content": "Synthetic reply", "reasoning_chars": 0, "finish_reason": "stop",
            "cached_tokens": 0, "prompt_tokens": 123, "completion_tokens": 83,
            "ttft_s": 2.2, "total_s": 5.5,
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

    def test_different_answers_counts_and_early_stops_are_reported(self):
        for change in ({"content": "Other"}, {"finish_reason": "length"},
                       {"reasoning_chars": 1}, {"completion_tokens": 82}):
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


if __name__ == "__main__":
    unittest.main()
