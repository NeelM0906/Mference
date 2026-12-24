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
            for ram in sim.RAM:
                row = sim.scenario("gemmaR4", ram, prompt=prompt, output=4096)
                self.assertEqual(row["first_choice_context"], max(12288, first) if ram >= 32 else first)
        self.assertEqual(sim.kv_bytes("gemmaR4", 12288) - sim.kv_bytes("gemmaR4", 8192), 64 * sim.MIB)

    def test_smallest_window_is_distinct_from_the_apps_first_choice(self):
        for model, first in [("gemmaR4", 12288), ("miniCPM15", 65536), ("swiftQwen4", 8192)]:
            row = sim.scenario(model, 32, prompt=512, output=128)
            self.assertEqual(row["context"], 4096)
            self.assertEqual(row["first_choice_context"], first)
            self.assertEqual(row["first_choice_bytes"] - row["resident_bytes"],
                             sim.kv_bytes(model, first) - sim.kv_bytes(model, 4096))

    def test_swift_compact_first_choice_is_specific_to_32_gib(self):
        for total, first in [(4096, 8192), (8192, 8192), (8193, 12288), (32768, 32768),
                             (32769, 36864), (61441, 65536), (65536, 65536)]:
            row = sim.scenario("swiftQwen4", 32, prompt=total - 512, output=512)
            self.assertEqual(row["first_choice_context"], first)
            self.assertEqual(row["first_choice_bytes"], row["pin_bytes"] +
                             row["graph_allowance_bytes"] + sim.kv_bytes("swiftQwen4", first))
        for ram in (8, 16, 24):
            row = sim.scenario("swiftQwen4", ram)
            self.assertEqual(row["first_choice_context"], 65536)
            self.assertEqual(row["plan"], "below-floor")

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

    def test_swift_inventory_conserves_the_pin_and_excludes_the_mtp_layer(self):
        inventory = sim.SWIFT_INVENTORY
        self.assertEqual(inventory["tensor_count"], 911)
        self.assertEqual(inventory["data_offset"], 11_006_432)
        self.assertEqual(len(inventory["inventory_sha256"]), 64)
        self.assertEqual(inventory["draft_bytes"], 486_792_192)
        self.assertEqual(sim.SWIFT_LAYER_BYTES,
                         (1_073_152,) * 24 + (1_122_304,) * 8 + (1_253_376,) * 8)
        self.assertEqual(sim.SWIFT_ROUTED, 11_458_838_528)
        self.assertEqual(sim.SWIFT_MATRICES, 1_748_025_344)
        self.assertEqual(inventory["target_shared_bytes"] + sim.SWIFT_ROUTED
                         + inventory["draft_bytes"] + inventory["data_offset"],
                         sim.read_pins()["swiftQwen4"]["bytes"])
        self.assertEqual(sim.SWIFT_MATRICES + inventory["token_embedding_bytes"]
                         + inventory["vector_bytes"] + inventory["indexer_matrix_bytes"],
                         inventory["target_shared_bytes"])
        self.assertEqual(inventory["table_shape"], [128, 160_003_584])
        self.assertEqual(inventory["table_type"], "IQ4_NL")
        self.assertEqual(inventory["table_offset"] + inventory["table_shape"][1] * sim.SWIFT_TABLE_ROW,
                         sim.read_pins()["swiftQwen4Table"]["bytes"])
        self.assertEqual(len(sim.SWIFT_TABLE_HEADS), 16)
        self.assertEqual(sum(sim.SWIFT_TABLE_HEADS), 160_003_086)
        self.assertEqual(sim.table_bytes(0), 0)
        self.assertEqual(sim.table_bytes(1), 263_168)  # a 72-byte row can cross a 16 KiB boundary

    def test_swift_sparse_estimate_includes_the_uncacheable_shared_matrices(self):
        low = sim.scenario("swiftQwen4", 8)
        self.assertEqual(low["active_expert_bytes"], 358_088_704)
        self.assertEqual(low["uniform_hit"], 0)
        self.assertEqual(low["shared_stream_bytes_per_decode"], 202_948_608)
        self.assertEqual(low["routed_stream_bytes_per_decode"], 358_088_704)
        self.assertEqual(low["best_stream_bytes_per_decode"], 561_037_312)
        self.assertEqual(low["table_stream_bytes_per_decode"], 263_168)
        self.assertEqual(low["stream_bytes_per_decode"], 561_037_312 + 263_168)
        self.assertGreater(low["hit_needed_at_12_tps"], 1)
        self.assertAlmostEqual(low["decode_io_s"], 511 * low["stream_bytes_per_decode"] / 2e9)
        self.assertAlmostEqual(sim.scenario("swiftQwen4", 8, prompt=32)["prefill_expert_fraction"],
                               1 - (248 / 256) ** 32)
        mid = sim.scenario("swiftQwen4", 16)
        self.assertEqual(mid["plan"], "below-floor")
        self.assertGreater(mid["uniform_hit"], 0)
        self.assertLess(mid["uniform_hit"], 1)
        self.assertGreater(mid["stream_bytes_per_decode"], mid["best_stream_bytes_per_decode"])

    def test_swift_table_is_paged_separately_from_the_routed_matrices(self):
        short = sim.scenario("swiftQwen4", 32, prompt=4096, output=1)
        long = sim.scenario("swiftQwen4", 32, prompt=32768, output=1)
        self.assertAlmostEqual(short["table_cold_bytes"] / sim.GIB, 0.95838, places=5)
        self.assertAlmostEqual(long["table_cold_bytes"] / sim.GIB, 5.65370, places=5)
        self.assertLess(long["table_cold_bytes"], 11_520_258_240)
        self.assertEqual(short["pin_bytes"], 14_020_075_488)
        self.assertEqual(short["decode_io_s"], 0)
        warm = sim.scenario("swiftQwen4", 32, prompt=61440, output=4096)
        self.assertGreater(warm["table_eviction_bytes"], 0)
        self.assertEqual(warm["routed_stream_bytes_per_decode"], 0)
        self.assertEqual(warm["shared_stream_bytes_per_decode"], 0)
        self.assertEqual(warm["stream_bytes_per_decode"], warm["table_stream_bytes_per_decode"])
        self.assertGreater(warm["table_stream_bytes_per_decode"],
                           (warm["table_cold_bytes"] - warm["table_prefill_bytes"]) / 4095)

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

    def test_gemma_ffn_pages_match_the_pinned_tensor_directory(self):
        layers = sim.gemma_ffn_pages()
        self.assertEqual(len(layers), 48)
        self.assertEqual(sim.GEMMA_FFN, 5_142_528_000)
        self.assertEqual(sum(upload for _, upload in layers), 5_144_051_712)
        self.assertEqual(max(upload for _, upload in layers), 114_786_304)
        for released, upload in layers:
            self.assertLess(released, upload)
            self.assertEqual((released % sim.PAGE, upload % sim.PAGE), (0, 0))
            self.assertLessEqual(upload, sim.GEMMA_SLOT)
        # Even moving a matrix within a page must invalidate its audited offsets.
        with self.assertRaises(ValueError):
            sim.gemma_ffn_pages((sim.GEMMA_DOWN[0] + 32, *sim.GEMMA_DOWN[1:]))

    def test_hypothetical_streaming_never_changes_product_admission(self):
        rows = {(r["ram_gib"], r["context"], r["runtime_mib"], r["unavailable_mib"], r["ssd_gb_s"]): r
                for r in sim.gemma_streaming()}
        self.assertEqual(len(rows), 48)
        self.assertNotIn(12, sim.RAM)
        self.assertEqual(sim.scenario("gemmaR4", 8)["plan"], "below-floor")
        for context in (4096, 8192):
            low = rows[8, context, 1536, 0, 4]
            self.assertEqual(low["streamed_layers"], 48)
            self.assertLess(low["margin_bytes"] + low["staging_bytes"], 0)
            self.assertIsNone(low["io_only_ceiling_tps"])
        lean = rows[8, 8192, 1024, 0, 4]
        self.assertEqual(lean["streamed_layers"], 48)
        self.assertLess(lean["io_only_ceiling_tps"], 0.78)
        for unavailable, layers, transfer in ((0, 12, 1_316_421_632), (2048, 33, 3_513_696_256)):
            row = rows[12, 8192, 1536, unavailable, 4]
            self.assertEqual(row["streamed_layers"], layers)
            self.assertEqual(row["staging_bytes"], 256 * sim.MIB)
            self.assertEqual(row["read_bytes_per_sweep"], transfer)
            self.assertEqual(row["request_read_bytes"], (7 + 127) * transfer)
            self.assertAlmostEqual(row["io_only_ceiling_tps"], 4e9 / transfer)
            self.assertEqual(row["margin_bytes"], (8192 - unavailable - 1536 - 608 - 256) * sim.MIB
                             - 7_381_377_792 + row["released_bytes"])

    def test_synthetic_routes_keep_every_selected_expert_and_expose_skew(self):
        rows = {(row["quant"], row["budget_gib"], row["synthetic_routes"]): row
                for row in sim.route_sensitivity()}
        self.assertEqual(len(rows), 24)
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

    def test_swift_route_sensitivity_uses_the_real_40_layer_mix_and_keeps_eight_ids(self):
        routes = list(sim.synthetic_routes("repeat 7", 4, 256, 8))
        self.assertEqual(routes, list(sim.synthetic_routes("repeat 7", 4, 256, 8)))
        for a, b in zip(routes, routes[1:]):
            self.assertEqual(len(set(a)), 8)
            self.assertEqual(len(set(a) & set(b)), 7)
            self.assertTrue(all(0 <= i < 256 for i in a))
        rows = {(r["budget_gib"], r["synthetic_routes"]): r
                for r in sim.route_sensitivity() if r["quant"] == "IQ2_S"}
        self.assertEqual(len(rows), 8)
        for pattern in ("uniform", "6 of 32 favored", "repeat 6", "repeat 7"):
            low = rows[4, pattern]
            self.assertEqual(low["cached_per_layer"], 0)
            self.assertEqual(low["hit_rate"], 0)
            self.assertEqual(low["active_expert_bytes"], 358_088_704)
            self.assertEqual(low["stream_bytes_per_decode"], 561_037_312 + 263_168)
        self.assertEqual(rows[6, "uniform"]["cached_per_layer"], 43)
        self.assertAlmostEqual(rows[6, "uniform"]["hit_rate"], 43 / 256, delta=0.02)
        self.assertGreaterEqual(rows[6, "repeat 7"]["hit_rate"], 7 / 8)
        self.assertLess(rows[6, "repeat 7"]["required_gb_s_at_12_tps"], 1)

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
                self.assertEqual(len(list(csv.DictReader(f))), 24)
            with (out / "gemma_streaming.csv").open() as f:
                self.assertEqual(len(list(csv.DictReader(f))), 48)
            inputs = json.loads((out / "inputs.json").read_text())
            self.assertEqual(inputs["pins"], sim.read_pins())
            self.assertEqual(inputs["gemma_streaming"]["ffn_bytes"], 5_142_528_000)
            self.assertTrue(inputs["gemma_streaming"]["hypothetical"])
            self.assertEqual(inputs["swift_layer_expert_bytes"], list(sim.SWIFT_LAYER_BYTES))
            self.assertEqual(inputs["swift_inventory"]["inventory_sha256"],
                             sim.SWIFT_INVENTORY["inventory_sha256"])
            summary = (out / "summary.md").read_text()
            self.assertIn("simulation", summary.lower())
            self.assertIn("Hypothetical Gemma", summary)
            self.assertIn("3.04", summary)
            self.assertIn("358.1 MB", summary)
            self.assertNotIn("expert traffic is unknown", summary)


if __name__ == "__main__":
    unittest.main()
