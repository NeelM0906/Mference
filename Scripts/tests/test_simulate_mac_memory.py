import csv
import json
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import simulate_mac_memory as sim


class MemorySimulationTests(unittest.TestCase):
    def test_profile_is_bound_to_the_current_product_pins(self):
        pins = sim.read_pins()
        self.assertEqual(pins["swiftQwen4"]["bytes"] + pins["swiftQwen4Table"]["bytes"], 25_540_333_728)
        with tempfile.TemporaryDirectory() as tmp:
            src = Path(tmp) / "ProductWeights.swift"
            for original in ("7_381_377_792", pins["miniCPM15"]["sha256"], "swiftQwen4Table"):
                src.write_text(sim.PINS.read_text().replace(original, "0"))
                with self.assertRaises(ValueError):
                    sim.read_pins(src)

    def test_cache_matches_swift_allocator_fixtures(self):
        for tokens, mib in [(1, 84), (257, 168), (4096, 544), (8192, 608), (32768, 992), (65536, 1504)]:
            self.assertEqual(sim.kv_bytes("gemmaR4", tokens), mib * sim.MIB)
        self.assertEqual(sim.kv_bytes("miniCPM15", 65536), 952 * sim.MIB)
        self.assertEqual(sim.kv_bytes("swiftQwen4", 32768), 500 * sim.MIB)
        self.assertEqual(sim.kv_bytes("swiftQwen4", 65536), 776_601_600)

    def test_gemma_first_choice_can_keep_a_followup_without_a_resize(self):
        for prompt, first in [(3072, 8192), (3073, 12288), (3489, 12288),
                              (7168, 12288), (7169, 16384), (61440, 65536)]:
            row = sim.scenario("gemmaR4", 32, prompt=prompt, output=4096)
            self.assertEqual(row["first_choice_context"], first)
        self.assertEqual(sim.kv_bytes("gemmaR4", 12288) - sim.kv_bytes("gemmaR4", 8192), 64 * sim.MIB)

    def test_smallest_window_is_distinct_from_the_apps_first_choice(self):
        for model, first in [("gemmaR4", 8192), ("miniCPM15", 65536), ("swiftQwen4", 65536)]:
            row = sim.scenario(model, 32, prompt=512, output=128)
            self.assertEqual(row["context"], 4096)
            self.assertEqual(row["first_choice_context"], first)
            self.assertEqual(row["first_choice_bytes"] - row["resident_bytes"],
                             sim.kv_bytes(model, first) - sim.kv_bytes(model, 4096))

    def test_no_eight_gib_case_or_pressure_case_is_admitted(self):
        rows = list(sim.matrix())
        self.assertEqual({row["ram_gib"] for row in rows}, {8, 16, 24, 32})
        self.assertEqual({row["pressure"] for row in rows}, {"normal", "warning", "critical"})
        self.assertGreater(len({row["ssd_gb_s"] for row in rows}), 1)
        self.assertGreater(len({row["prompt"] for row in rows}), 1)
        self.assertGreater(len({row["output"] for row in rows}), 1)
        for row in rows:
            if row["ram_gib"] == 8 or row["pressure"] != "normal":
                self.assertNotEqual(row["plan"], "within-budget")
        self.assertEqual(sim.scenario("swiftQwen4", 24)["plan"], "below-floor")
        self.assertEqual(sim.scenario("gemmaR4", 16)["plan"], "within-budget")
        self.assertEqual(sim.scenario("gemmaR4", 16, pressure="warning")["plan"], "pressure")

    def test_dense_io_counts_one_fewer_decode_than_output_tokens(self):
        row = sim.scenario("gemmaR4", 8, prompt=300, output=1)
        self.assertEqual(row["budget_bytes"], 4 * sim.GIB)
        self.assertEqual(row["decode_io_s"], 0)
        # Dense projections and tied output head only. Norms stay out of
        # this optimistic lower bound as they do in the FFN alternatives.
        self.assertEqual(row["stream_bytes_per_decode"], 5_248_548_864)
        self.assertEqual(sim.scenario("gemmaR4", 16)["stream_bytes_per_decode"], 0)
        slow = sim.scenario("gemmaR4", 8, output=129, ssd_gb_s=1)
        fast = sim.scenario("gemmaR4", 8, output=129, ssd_gb_s=4)
        self.assertAlmostEqual(slow["decode_io_s"], fast["decode_io_s"] * 4)
        self.assertAlmostEqual(fast["decode_io_s"], fast["stream_bytes_per_decode"] * 128 / 4e9)

    def test_mini_sparse_bounds_distinguish_uniform_and_clustered_routing(self):
        row = sim.scenario("miniCPM15", 8, prompt=32, output=256)
        self.assertEqual(row["active_expert_bytes"], 824_311_808)
        self.assertAlmostEqual(row["prefill_expert_fraction"], 1 - 0.9 ** 32)
        self.assertAlmostEqual(row["hit_needed_at_12_tps"], 1 - 2e9 / (12 * 824_311_808))
        self.assertLess(row["uniform_hit"], row["hit_needed_at_12_tps"])
        self.assertLess(row["best_stream_bytes_per_decode"], row["stream_bytes_per_decode"])
        self.assertEqual(sim.scenario("miniCPM15", 16)["stream_bytes_per_decode"], 0)

    def test_swift_table_is_paged_and_unknown_main_traffic_stays_unknown(self):
        low = sim.scenario("swiftQwen4", 8)
        self.assertIsNone(low["stream_bytes_per_decode"])
        self.assertIsNone(low["decode_io_s"])
        short = sim.scenario("swiftQwen4", 32, prompt=4096, output=1)
        long = sim.scenario("swiftQwen4", 32, prompt=32768, output=1)
        self.assertAlmostEqual(short["table_cold_bytes"] / sim.GIB, 0.95, places=2)
        self.assertAlmostEqual(long["table_cold_bytes"] / sim.GIB, 5.64, places=2)
        self.assertLess(long["table_cold_bytes"], 11_520_258_240)
        self.assertEqual(short["pin_bytes"], 14_020_075_488)
        self.assertEqual(short["decode_io_s"], 0)
        self.assertGreater(sim.scenario("swiftQwen4", 32, prompt=61440, output=4096)["table_eviction_bytes"], 0)

    def test_invalid_inputs_never_produce_fit_or_speed_claims(self):
        for args in ({"ssd_gb_s": 0}, {"ssd_gb_s": float("nan")}, {"pressure": "unsafe"},
                     {"prompt": 0}, {"output": -1}, {"prompt": 65536, "output": 1}):
            with self.assertRaises(ValueError):
                sim.scenario("gemmaR4", 8, **args)

    def test_ffn_storage_replaces_only_144_matrices_and_preserves_norms(self):
        sizes = sim.gemma_variants()
        self.assertEqual(list(sizes.values()), [7_381_377_792, 5_888_385_792, 5_269_070_592, 4_959_412_992])
        for size in sizes.values():
            self.assertGreater(size + sim.kv_bytes("gemmaR4", 4096) + 1536 * sim.MIB, 6 * sim.GIB)

    def test_synthetic_routes_keep_every_selected_expert_and_expose_skew(self):
        rows = {(row["quant"], row["budget_gib"], row["synthetic_routes"]): row
                for row in sim.route_sensitivity()}
        self.assertEqual(len(rows), 16)
        for quant, expected_slots in [("Q4_K_M", [21, 62]), ("Q3_K_M", [33, 89])]:
            for budget, slots in zip((4, 6), expected_slots):
                uniform = rows[quant, budget, "uniform"]
                self.assertEqual(uniform["cached_per_layer"], slots)
                self.assertAlmostEqual(uniform["hit_rate"], slots / 160, delta=0.02)
                repeat = rows[quant, budget, "repeat 14"]
                self.assertGreaterEqual(repeat["hit_rate"], 14 / 16)
                self.assertLess(repeat["stream_bytes_per_decode"], uniform["stream_bytes_per_decode"])
                self.assertLess(repeat["required_gb_s_at_12_tps"], 2)
                self.assertAlmostEqual(repeat["required_gb_s_at_12_tps"],
                                       repeat["stream_bytes_per_decode"] * 12 / 1e9)

    def test_report_is_reproducible_without_weights_and_keeps_every_scenario(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            sim.write_report(out)
            before = {p.name: p.read_bytes() for p in out.iterdir()}
            sim.write_report(out)
            self.assertEqual(before, {p.name: p.read_bytes() for p in out.iterdir()})
            with (out / "scenarios.csv").open() as f:
                rows = list(csv.DictReader(f))
            self.assertEqual(len(rows), len(list(sim.matrix())))
            with (out / "routing.csv").open() as f:
                self.assertEqual(len(list(csv.DictReader(f))), 16)
            self.assertEqual(json.loads((out / "inputs.json").read_text())["pins"], sim.read_pins())
            self.assertIn("simulation", (out / "summary.md").read_text().lower())


if __name__ == "__main__":
    unittest.main()
