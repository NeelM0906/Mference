#!/usr/bin/env python3
"""Offline Mac memory and SSD scenarios. Reads source pins, never weights or live hardware.

The pin-specific inputs below come from GGUF metadata and tensor directories.
The traffic estimates use synthetic selections, never measured model traces.
"""
import argparse
from collections import Counter, OrderedDict
import csv
from functools import cache
import hashlib
import itertools
import json
import math
from pathlib import Path
import random
import re


MIB, GIB, PAGE = 1 << 20, 1 << 30, 1 << 14
PINS = Path(__file__).resolve().parents[1] / "Sources/MferenceEngine/ProductWeights.swift"
# Bind the archived layout to both the digest and length of the approved pin.
# The header digests cover the GGUF magic through the last tensor entry,
# excluding padding. The Swift table is the byte-identical second Qwen4 shard.
AUDIT = {
    "gemmaR4": (7_381_377_792, "353689371aa274a6f697d68e81894b2909449139fdc817c9c96b9fd15cd91fa5",
                15_817_981, "c3babdf6060b6bc851ac90f409ca1192c673ff1a8d091eb51bd5c6b0b9aeaa9f"),
    "miniCPM15": (9_775_936_800, "ccf8adba767a0a9ab9314379fb6f0d73ccb099e65491879b9f7386a7f6100b27",
                  5_149_062, "05c0f89bca8c62a1b826925b5cf25b7edb6a4ee32ae95c17e2741dc55b8caeff"),
    "swiftQwen4": (14_020_075_488, "db810cf9580d04ed27683fe675c56eb771a469e1ece200b28391f2bb2a06aee0",
                   None, None),
    "swiftQwen4Table": (11_520_258_240, "419b93856e79a6f2338160d98d3b6b75042c57786af92c3010405b7b808dc4b4",
                        173, "e8ae426228f846d913f42fc8bd0f656d65d37158cf852162cb02f8ae5c4aa9c9"),
}
# Model, physical memory floor in GiB and graph/scratch allowance in MiB.
# Mirrors EngineTypes.swift and LlamaKVCapacity.swift. No live reservations.
MODELS = {
    "gemmaR4": ("Gemma 4 R4 Q4_K_M", 16, 1536),
    "miniCPM15": ("MiniCPM5 Q4_K_M", 16, 1536),
    "swiftQwen4": ("Swift-Qwen4 IQ2_S", 32, 2560),
}
RAM = (8, 16, 24, 32)
PRESSURE = ("normal", "warning", "critical")
SSD = (1, 2, 4)
WORKLOADS = ((32, 64), (512, 128), (3584, 512), (7680, 512), (16384, 2048),
             (30720, 2048), (61440, 4096))
# The directory totals by role include FP32 norms. Remove them for the
# matrix-only traffic bound. The tied embedding and output head count once.
GEMMA_FFN = 5_143_265_280 - 4 * 48 * 3840
GEMMA_ATTENTION = 1_395_048_448 - 4 * (48 * 3840 + 2 * (40 * 256 + 8 * 512))
GEMMA_MATRICES = 825_753_600 + GEMMA_ATTENTION + GEMMA_FFN
# Absolute down-projection offsets from the pinned R4 tensor directory. Each
# is followed by gate, a retained 3,840-element F32 norm, then up.
GEMMA_DOWN = (
    870_174_976, 1_013_547_296, 1_156_919_616, 1_300_291_936, 1_443_664_256, 1_594_964_384,
    1_736_309_184, 1_862_447_584, 1_990_613_504, 2_131_958_304, 2_258_096_704, 2_394_190_432,
    2_537_562_752, 2_663_701_152, 2_789_839_552, 2_933_211_872, 3_059_350_272, 3_195_444_000,
    3_336_788_800, 3_464_954_720, 3_591_093_120, 3_732_437_920, 3_860_603_840, 3_996_697_568,
    4_138_042_368, 4_264_180_768, 4_392_346_688, 4_533_691_488, 4_659_829_888, 4_795_923_616,
    4_939_295_936, 5_065_434_336, 5_191_572_736, 5_334_945_056, 5_461_083_456, 5_597_177_184,
    5_738_521_984, 5_866_687_904, 5_992_826_304, 6_134_171_104, 6_262_337_024, 6_398_430_752,
    6_541_803_072, 6_685_175_392, 6_828_547_712, 6_971_920_032, 7_115_292_352, 7_266_592_480,
)
GEMMA_SLOT = 128 * MIB
GEMMA_STREAMING = dict(
    hypothetical=True, ffn_bytes=GEMMA_FFN, slots=2, slot_bytes=GEMMA_SLOT,
    prompt=3584, output=128, batch=512,
    layout_sha256="f245d2f7cb3427092d83f6e2ffe00dc3117ea35ccf3da84c2eae7ade99477813",
)
MINI_EXPERTS, MINI_SELECTED = 160, 16
# Bytes per expert in layers 1...27, summed over the routed tensors' last
# dimension in the pinned Q4 tensor directory. Layer 0 is dense.
MINI_LAYER_BYTES = (2_310_144,) * 2 + (2_170_880,) * 2 + (2_039_808,) * 2 + (1_769_472,) * 20 + (3_088_384,)
MINI_ROUTED = sum(MINI_LAYER_BYTES) * MINI_EXPERTS
# Portable summary of the verified Swift IQ2_S tensor directories. The JSON
# digests identify those inventories separately from the checkpoint pins.
SWIFT_INVENTORY = dict(
    inventory_sha256="658025e58584ad4b4ffd48165b621f5a803b41bcb38ec7ead2a52b1afe0eae8d",
    tensor_count=911, data_offset=11_006_432, draft_bytes=486_792_192,
    target_shared_bytes=2_063_438_336, token_embedding_bytes=286_064_640,
    vector_bytes=3_133_952, indexer_matrix_bytes=26_214_400,
    table_inventory_sha256="16f1017bfd6647d73e8dc988db6683f7212218621b31ceff2c2882118a100b53",
    table_offset=192, table_type="IQ4_NL", table_shape=[128, 160_003_584],
)
SWIFT_EXPERTS, SWIFT_SELECTED = 256, 8
# Target layer count, down type and matching gate/up types. Block 40 is MTP.
SWIFT_GROUPS = ((24, "IQ3_XXS", "IQ2_S"), (8, "IQ3_S", "IQ2_S"), (8, "IQ3_S", "IQ3_XXS"))
SWIFT_BLOCK_BYTES = {"IQ2_S": 82, "IQ3_XXS": 98, "IQ3_S": 110}
SWIFT_LAYER_BYTES = tuple(
    2048 * 512 // 256 * (SWIFT_BLOCK_BYTES[down] + 2 * SWIFT_BLOCK_BYTES[gate])
    for count, down, gate in SWIFT_GROUPS for _ in range(count))
SWIFT_ROUTED = sum(SWIFT_LAYER_BYTES) * SWIFT_EXPERTS
# Optimistic mandatory traffic. The 486 remaining matrices include the
# output head and shared experts. Ignore indexer reads even where needed.
SWIFT_MATRICES = (SWIFT_INVENTORY["target_shared_bytes"] - SWIFT_INVENTORY["token_embedding_bytes"]
                  - SWIFT_INVENTORY["vector_bytes"] - SWIFT_INVENTORY["indexer_matrix_bytes"])
SWIFT_TABLE_ROW = 128 // 32 * 18  # IQ4_NL
# qwen4exp.ple.head_vocab_sizes. The ranges are contiguous on this pin.
SWIFT_TABLE_HEADS = (10_000_019, 10_000_079, 10_000_103, 10_000_121, 10_000_139, 10_000_141,
                     10_000_169, 10_000_189, 10_000_223, 10_000_229, 10_000_247, 10_000_253,
                     10_000_261, 10_000_271, 10_000_303, 10_000_339)
# Separate research-only MiniCPM5-15B-A2.5B-Q3_K_M header receipt.
MINI_Q3 = dict(size=7_511_274_784, routed=6_191_841_280,
               header_sha256="b72729a9b0ef62371a1e54cc5687f13574aa9701944e824dbb6e684222c760d0")
ROUTE_SEED, PREFILL, DECODE = 20261221, 32, 256


def read_pins(path=PINS):
    source = path.read_text()
    pins = {}
    for key, (size, digest, header, header_sha) in AUDIT.items():
        match = re.search(rf"\blet\s+{key}\s*=\s*File\(\s*"
                          r'fileName:\s*"([^"]+)",\s*sizeBytes:\s*([\d_]+),\s*'
                          r'sha256:\s*"([a-f0-9]{64})"\s*\)', source)
        if not match or int(match[2]) != size or match[3] != digest:
            raise ValueError(f"Missing or changed {key} pin. Re-audit the GGUF layout before simulating.")
        pins[key] = dict(file=match[1], bytes=size, sha256=digest, header_bytes=header, header_sha256=header_sha)
    return pins


def kv_bytes(model, positions):
    """Text KV for one sequence. Swift uses the 32 GiB target-only policy."""
    if not 1 <= positions <= 65_536:
        raise ValueError("Position count outside the app planning envelope")
    cells = (positions + 255) // 256 * 256
    if model == "gemmaR4":
        # 40 sliding layers and 8 global layers. FP16 K and V, no sharing.
        local = min(cells, 1024 + 512)
        return 2 * 2 * (local * 40 * 8 * 256 + cells * 8 * 512)
    if model == "miniCPM15":
        return cells * 28 * 2 * 128 * 2 // 32 * 34  # Q8_0
    if model == "swiftQwen4":
        attention = 2 * 256 * 2 // 32 * 34
        if cells <= 32768:
            return cells * 10 * (attention + 512)
        return 10 * (cells * (attention + 64) + (8192 + 256) * 256)
    raise ValueError("Unknown model")


@cache
def table_page_counts():
    """Group pages by the chance a uniform draw from each head misses them."""
    width = SWIFT_TABLE_ROW
    start = SWIFT_INVENTORY["table_offset"]
    counts = Counter()
    edges = {}
    # A row straddling a page boundary touches both pages. Interior alignments
    # repeat every nine pages. Adjacent heads can share their boundary page.
    period = width // math.gcd(width, PAGE)
    for rows in SWIFT_TABLE_HEADS:
        end = start + rows * width
        first, last = start // PAGE, (end - 1) // PAGE

        def missed(page):
            lo = max(0, (page * PAGE - start) // width)
            hi = min(rows, ((page + 1) * PAGE - start + width - 1) // width)
            return 1 - (hi - lo) / rows

        for page in {first, last}:
            edges[page] = edges.get(page, 1.0) * missed(page)
        for page in range(first + 1, min(first + 1 + period, last)):
            counts[missed(page)] += 1 + (last - 1 - page) // period
        start = end
    counts.update(edges.values())
    return tuple(counts.items())


def table_bytes(tokens):
    """Expected distinct bytes of 16 KiB pages over independent token lookups."""
    return round(PAGE * sum(count * (1 - miss ** tokens) for miss, count in table_page_counts()))


def scenario(model, ram_gib, pressure="normal", ssd_gb_s=2, prompt=3584, output=512):
    if (model not in MODELS or ram_gib not in RAM or pressure not in PRESSURE
            or not math.isfinite(ssd_gb_s) or ssd_gb_s <= 0
            or type(prompt) is not int or type(output) is not int
            or min(prompt, output) < 1 or prompt + output > 65536):
        raise ValueError("Invalid simulation inputs")
    _, floor, graph_mib = MODELS[model]
    # Smallest 4K-aligned window for this request. A real session can keep a
    # larger window, and a resize can require both old and new allocations.
    positions = math.ceil((prompt + output) / 4096) * 4096
    ram = ram_gib * GIB
    budget = ram - max(ram // 4, 4 * GIB)
    pin = AUDIT[model][0]
    kv = kv_bytes(model, positions)
    graph = graph_mib * MIB
    needed = pin + kv + graph
    first = 65536
    if model == "gemmaR4":
        followup = math.ceil((prompt + output + 1024) / 4096) * 4096
        first = min(65536, max(12288 if ram_gib >= 32 else 8192, followup))
    elif model == "swiftQwen4" and ram_gib == 32:
        first = max(8192, positions)
    capacity = max(0, budget - kv - graph)
    plan = ("below-floor" if ram_gib < floor else "pressure" if pressure != "normal"
            else "over-budget" if needed > budget else "within-budget")
    # The first output is sampled from prefill logits. Each subsequent
    # output requires one serial target evaluation in this no-draft model.
    steps = output - 1
    active = uniform_hit = required_hit = touched = None
    table = prefill_table = table_stream = shared_stream = routed_stream = 0
    if model == "gemmaR4":
        # Every dense matrix must be visited per serial token. Ignore all
        # other weights and overhead in this optimistic lower bound on reads.
        best = shared_stream = max(0, GEMMA_MATRICES - capacity)
    else:
        if model == "miniCPM15":
            experts, selected, routed = MINI_EXPERTS, MINI_SELECTED, MINI_ROUTED
            shared = pin - routed
        else:
            experts, selected, routed = SWIFT_EXPERTS, SWIFT_SELECTED, SWIFT_ROUTED
            shared = SWIFT_MATRICES
            prefill_table = table_bytes(prompt)
            table = table_bytes(prompt + steps)
            if steps:
                # A uniform-page cache approximation with only the RAM left
                # after full main-shard residency. Charge at least cold misses.
                pages = sum(count for _, count in table_page_counts())
                spare_pages = max(0, budget - needed) // PAGE
                table_stream = max((table - prefill_table) / steps,
                                   table_bytes(1) * (1 - min(spare_pages / pages, 1)))
        active = routed // experts * selected
        shared_stream = max(0, shared - capacity)
        uniform_hit = min(1, max(0, capacity - shared) / routed)
        routed_stream = active * (1 - uniform_hit)
        best = max(0, shared + active - capacity)  # repeated IDs, no table traffic
        required_hit = max(0, 1 - (ssd_gb_s * 1e9 / 12 - shared_stream - table_stream) / active)
        touched = 1 - (1 - selected / experts) ** prompt
    stream = shared_stream + routed_stream + table_stream
    return dict(model=model, ram_gib=ram_gib, pressure=pressure, ssd_gb_s=ssd_gb_s,
                prompt=prompt, output=output, context=positions, plan=plan, budget_bytes=budget,
                first_choice_context=first, first_choice_bytes=pin + graph + kv_bytes(model, first),
                pin_bytes=pin, kv_bytes=kv, graph_allowance_bytes=graph, resident_bytes=needed,
                budget_gap_bytes=max(0, needed - budget), active_expert_bytes=active,
                uniform_hit=uniform_hit, hit_needed_at_12_tps=required_hit, prefill_expert_fraction=touched,
                table_cold_bytes=table, table_prefill_bytes=prefill_table,
                table_eviction_bytes=max(0, table - max(0, budget - needed)),
                table_stream_bytes_per_decode=table_stream, shared_stream_bytes_per_decode=shared_stream,
                routed_stream_bytes_per_decode=routed_stream,
                best_stream_bytes_per_decode=best, stream_bytes_per_decode=stream,
                decode_io_s=stream * steps / (ssd_gb_s * 1e9))


def matrix():
    for model, ram, level, ssd, (prompt, output) in itertools.product(MODELS, RAM, PRESSURE, SSD, WORKLOADS):
        yield scenario(model, ram, level, ssd, prompt, output)


def gemma_variants():
    """Hypothetical storage for 48 sets of gate, up and down projections.

    Q3_K uses 110 bytes per 256 values, IQ2_S uses 82 (ggml-common.h).
    Preserve every other tensor, including norms, as well as file overhead.
    """
    original = AUDIT["gemmaR4"][0]
    blocks = 48 * 3840 * 15360 // 256
    return {"Pinned Q4_K_M": original,
            "Q3_K FFN": original - GEMMA_FFN + blocks * 3 * 110,
            "Q3_K down, IQ2_S gate and up": original - GEMMA_FFN + blocks * (110 + 2 * 82),
            "IQ2_S FFN": original - GEMMA_FFN + blocks * 3 * 82}


def gemma_ffn_pages(offsets=GEMMA_DOWN):
    """Return the bytes freed and read at each layer, cross-checked against the GGUF directory."""
    blocks = 3840 * 15360 // 256
    q4 = blocks * 144
    q6_down = {0, 1, 2, 3, 4, 5, 8, 11, 14, 17, 20, 23, 26, 29, 32, 35, 38, 41, 42, 43, 44, 45, 46, 47}
    directory, layers = [], []
    total = 0
    for i, down in enumerate(offsets):
        gate = down + (blocks * 210 if i in q6_down else q4)
        up = gate + q4 + 3840 * 4
        end = up + q4
        total += gate - down + 2 * q4
        # Hash compact JSON rows [name, dimensions, GGML type, absolute offset].
        directory.extend([(f"blk.{i}.ffn_down.weight", [15360, 3840], 14 if i in q6_down else 12, down),
                          (f"blk.{i}.ffn_gate.weight", [3840, 15360], 12, gate),
                          (f"blk.{i}.ffn_up.weight", [3840, 15360], 12, up)])
        # Credit complete matrix pages only. Read a single aligned interval including the norm.
        released = (gate + q4) // PAGE - math.ceil(down / PAGE) + end // PAGE - math.ceil(up / PAGE)
        layers.append((released * PAGE, (math.ceil(end / PAGE) - down // PAGE) * PAGE))
    digest = hashlib.sha256(json.dumps(directory, separators=(",", ":")).encode()).hexdigest()
    if (digest != GEMMA_STREAMING["layout_sha256"] or total != GEMMA_FFN
            or any(read > GEMMA_SLOT for _, read in layers)):
        raise ValueError("Gemma FFN layout or staging capacity changed. Re-audit the pinned tensor directory.")
    return layers


def gemma_streaming():
    """Separate sensitivity study. Each streamed layer is read once per physical sweep."""
    layers = gemma_ffn_pages()
    cfg = GEMMA_STREAMING
    staging = cfg["slots"] * cfg["slot_bytes"]
    sweeps = math.ceil(cfg["prompt"] / cfg["batch"]) + cfg["output"] - 1
    for ram, context, runtime, unavailable in itertools.product(
            (8, 12), (4096, 8192), (1024, MODELS["gemmaR4"][2]), (0, 2048)):
        budget = (ram - 4) * GIB - unavailable * MIB
        kv = kv_bytes("gemmaR4", context)
        margin = budget - AUDIT["gemmaR4"][0] - runtime * MIB - kv - staging
        released = read = 0
        for count, (credit, transfer) in enumerate(layers, 1):
            released += credit
            read += transfer
            if margin + released >= 0:
                break
        fits = margin + released >= 0
        for ssd in SSD:
            yield dict(ram_gib=ram, context=context, runtime_mib=runtime, unavailable_mib=unavailable,
                       budget_bytes=budget, kv_bytes=kv, staging_bytes=staging, streamed_layers=count,
                       released_bytes=released, margin_bytes=margin + released, read_bytes_per_sweep=read,
                       request_read_bytes=read * sweeps if fits else None, ssd_gb_s=ssd,
                       io_only_ceiling_tps=ssd * 1e9 / read if fits else None)


def synthetic_routes(pattern, layer, experts=MINI_EXPERTS, selected=MINI_SELECTED):
    """Generate every selected expert, without replacement within a token."""
    rng = random.Random(ROUTE_SEED + layer)
    pool = range(experts)
    previous = []
    for _ in range(PREFILL + DECODE):
        if pattern.endswith(" of 32 favored"):
            favored = int(pattern.split()[0])
            chosen = rng.sample(range(32), favored) + rng.sample(range(32, experts), selected - favored)
        elif pattern == "uniform" or not previous:
            chosen = rng.sample(pool, selected)
        else:
            keep = int(pattern.split()[-1])
            other = sorted(set(pool).difference(previous))
            chosen = rng.sample(previous, keep) + rng.sample(other, selected - keep)
        yield chosen
        previous = chosen


def route_sensitivity():
    """Keep all selected experts and measure byte hits on synthetic LRU caches."""
    # Q3 has only an aggregate receipt. Weight its layers equally.
    q3 = MINI_Q3["routed"]
    profiles = [
        ("miniCPM15", MINI_EXPERTS, MINI_SELECTED, [
            ("Q4_K_M", AUDIT["miniCPM15"][0] - MINI_ROUTED, MINI_LAYER_BYTES),
            ("Q3_K_M", MINI_Q3["size"] - q3, (q3 / MINI_EXPERTS / 27,) * 27)]),
        ("swiftQwen4", SWIFT_EXPERTS, SWIFT_SELECTED, [
            ("IQ2_S", SWIFT_MATRICES, SWIFT_LAYER_BYTES)]),
    ]
    for model, experts, selected, quants in profiles:
        cache_cases = []
        for quant, shared, sizes in quants:
            for budget in (4, 6):
                room = budget * GIB - MODELS[model][2] * MIB - kv_bytes(model, 4096) - shared
                slots = min(experts, int(max(0, room) // round(sum(sizes))))
                cache_cases.append((quant, budget, slots, sizes, max(0, -room)))
        skew = selected * 3 // 4
        for pattern in ("uniform", f"{skew} of 32 favored", f"repeat {skew}", f"repeat {selected * 7 // 8}"):
            hits = [0.0] * len(cache_cases)
            for layer in range(len(quants[0][2])):
                selections = list(synthetic_routes(pattern, layer, experts, selected))
                for index, (_, _, slots, sizes, _) in enumerate(cache_cases):
                    if slots == 0:
                        continue
                    lru = OrderedDict()
                    for step, ids in enumerate(selections):
                        # Count all hits before evicting the oldest IDs.
                        for expert in ids:
                            if expert in lru:
                                if step >= PREFILL:
                                    hits[index] += sizes[layer]
                                lru.move_to_end(expert)
                            else:
                                lru[expert] = None
                        while len(lru) > slots:
                            lru.popitem(last=False)
            for (quant, budget, slots, sizes, gap), hit_bytes in zip(cache_cases, hits):
                active = selected * sum(sizes)
                routed = active - hit_bytes / DECODE
                # Neither small Swift budget can retain the table. Treat each
                # draw as cold and report its cost independently of the routes.
                table = table_bytes(1) if model == "swiftQwen4" else 0
                stream = routed + gap + table
                yield dict(model=model, quant=quant, budget_gib=budget, synthetic_routes=pattern,
                           cached_per_layer=slots, active_expert_bytes=active,
                           hit_rate=hit_bytes / (active * DECODE), routed_stream_bytes_per_decode=routed,
                           shared_stream_bytes_per_decode=gap, table_stream_bytes_per_decode=table,
                           stream_bytes_per_decode=stream, required_gb_s_at_12_tps=12 * stream / 1e9)


def summary(rows, routes, streaming):
    gemma = scenario("gemmaR4", 8)
    mini = scenario("miniCPM15", 8)
    swift = scenario("swiftQwen4", 8)
    window_kv = gemma["kv_bytes"]
    gemma_gib = (gemma["pin_bytes"] + window_kv) / GIB
    reads = gemma["stream_bytes_per_decode"] / 1e9
    graph = gemma["graph_allowance_bytes"]
    paged = {r["ram_gib"]: r for r in streaming if r["context"] == 8192 and r["runtime_mib"] == 1536
             and r["unavailable_mib"] == 0 and r["ssd_gb_s"] == 4}
    lines = [
        "# Mac memory simulation",
        "",
        "**Keep 8 GiB disabled for these three checkpoints.** The lightest resident option, Gemma 4 R4, "
        f"takes {gemma_gib:.2f} GiB for its weights and compact 4K KV alone. The graph allowance "
        f"raises the estimate to {gemma['resident_bytes'] / GIB:.2f} GiB before macOS and other apps.",
        "",
        f"The {len(rows):,} scenarios use archived GGUF directory totals and the current product pins. "
        "No model runs here. Hardware qualification requires a separate test on each target Mac.",
        "",
        "## First text turn with 3,584 prompt and 512 reply tokens",
        "",
        "| Model | Minimum 4K resident GiB | First choice on 32 GiB | First choice GiB on 32 GiB | Normal-pressure tiers within plan |",
        "| --- | ---: | ---: | ---: | --- |",
    ]
    for model, (name, _, _) in MODELS.items():
        row = scenario(model, 32)
        tiers = [str(gib) for gib in RAM if (tier := scenario(model, gib))["plan"] == "within-budget"
                 and tier["first_choice_bytes"] <= tier["budget_bytes"]]
        lines.append(f"| {name} | {row['resident_bytes'] / GIB:.2f} | {row['first_choice_context']:,} "
                     f"| {row['first_choice_bytes'] / GIB:.2f} | {', '.join(tiers)} GiB |")
    lines += [
        "",
        "The planning budget leaves the larger of 4 GiB or one quarter of RAM free. Warning or critical "
        "pressure blocks a new allocation. Graph and scratch allowances are 1.5 GiB for Gemma and "
        "MiniCPM5 and 2.5 GiB for Swift. The engine also checks available RAM and Metal capacity. "
        "Gemma requests 8,192 positions below 32 GiB. A resize may need both contexts. The Swift table is separate.",
        "",
        "## What an 8 GiB experiment would need",
        "",
        f"**Dense Gemma.** The serial decode estimate counts {GEMMA_MATRICES / 1e9:.3f} GB of dense "
        "matrices, including the shared output head once. Subtract what fits after a 544 MiB KV and "
        "1,536 MiB graph allowance. The standard plan leaves 4 GiB to macOS and other apps on an "
        "8 GiB machine. The optimistic case leaves only 2 GiB. CPU and GPU share physical memory.",
        "",
        "| Memory for engine | Room for matrices | Minimum SSD read per decode | Required at 12 tokens/s |",
        "| ---: | ---: | ---: | ---: |",
    ]
    for budget in (4, 6):
        room = budget * GIB - window_kv - graph
        deficit = (GEMMA_MATRICES - room) / 1e9
        lines.append(f"| {budget} GiB | {room / 1e9:.3f} GB | {deficit:.3f} GB | {12 * deficit:.1f} GB/s |")
    lines += [
        "",
        "**Sparse MiniCPM5.** Each token selects 16 of 160 experts at 27 layers, "
        f"{mini['active_expert_bytes'] / 1e6:.1f} MB of routed tensors. Under uniform independent routing "
        f"the 4 GiB plan holds {mini['uniform_hit']:.1%} of those bytes after the shared weights, graph "
        f"and 4K KV. A 32-token prompt touches {scenario('miniCPM15', 8, prompt=32)['prefill_expert_fraction']:.1%} "
        "of experts on average. These SSD scenarios assume the standard 4 GiB budget.",
        "",
        "| Assumed useful SSD GB/s | Gemma minimum ms/decode | MiniCPM5 uniform ms/decode | MiniCPM5 hit rate needed for 12 tokens/s |",
        "| ---: | ---: | ---: | ---: |",
    ]
    for ssd in SSD:
        row = scenario("miniCPM15", 8, ssd_gb_s=ssd)
        lines.append(f"| {ssd} | {1000 * reads / ssd:,.0f} | {row['stream_bytes_per_decode'] / (ssd * 1e6):,.0f} "
                     f"| {row['hit_needed_at_12_tps']:.1%} |")
    lines += [
        "",
        "**Swift-Qwen4.** The resident plan includes the full 14.02 GB main shard. For serial decode, "
        "the 40 target layers select eight of 256 experts each. The 120 routed tensors occupy "
        f"{SWIFT_ROUTED / 1e9:.3f} GB, of which {swift['active_expert_bytes'] / 1e6:.1f} MB are selected per step. "
        "The target-only traffic estimate excludes block 40 (the draft), the token embedding, "
        "one-dimensional tensors and the indexer. The remaining 486 shared matrices still total "
        f"{SWIFT_MATRICES / 1e9:.3f} GB. After 4K KV and graph space, the 4 GiB budget is "
        f"{swift['shared_stream_bytes_per_decode'] / 1e6:.1f} MB short for these matrices alone. "
        f"Even with ideal reuse, the main shard requires at least {swift['best_stream_bytes_per_decode'] / 1e6:.1f} MB "
        f"per serial step, or {12 * swift['best_stream_bytes_per_decode'] / 1e9:.2f} GB/s at 12 tokens/s.",
        "",
        "Each token also reads 16 rows of 72 bytes from the separate 11.52 GB IQ4_NL table. "
        "With independent uniform draws within each head, distinct 16 KiB pages total about "
        f"{table_bytes(4096) / GIB:.2f} GiB for 4,096 positions and {table_bytes(32768) / GIB:.2f} GiB "
        "for 32,768. These estimates account for rows crossing page boundaries. Repeated n-grams, "
        "page eviction and filesystem read-ahead can change actual traffic.",
        "",
        "## Separate 8 GiB experiments",
        "",
        "**Try exact MiniCPM5 Q4 expert caching first.** It can preserve the selected experts and "
        "weight values. Whether the cache would be useful depends on locality. The table below models "
        "an LRU cache in each layer, with no dropped experts. No measured routing trace was available. "
        f"Each synthetic layer warms on {PREFILL} tokens and then processes {DECODE} decode steps.",
        "",
        "| Model | Synthetic selection | Engine budget | Experts cached per layer | Routed bytes hit | SSD GB/s at 12 tokens/s |",
        "| --- | --- | ---: | ---: | ---: | ---: |",
    ]
    for row in routes:
        if row["quant"] != "Q3_K_M":
            lines.append(f"| {MODELS[row['model']][0]} | {row['synthetic_routes']} | "
                         f"{row['budget_gib']} GiB | {row['cached_per_layer']} "
                         f"| {row['hit_rate']:.1%} | {row['required_gb_s_at_12_tps']:.2f} |")
    lines += [
        "",
        "‘Favored’ draws three quarters of the IDs from a fixed group of 32. ‘Repeat’ keeps that "
        "many IDs from the previous token and draws the rest from outside its selection. "
        "Swift reserves room for shared matrices first and assumes cold table reads. At 4 GiB "
        "no expert slots remain. At 6 GiB the engine would leave macOS and other apps just 2 GiB. "
        "Strong reuse is a hypothesis. Measure the actual byte hit rate, page amplification, prefill "
        "stalls, swap and answer quality before considering a release. A different execution path can "
        "still change output numerically.",
        "",
        "**Changing quantization requires separate quality checks.** The additional Q3_K_M rows in "
        "routing.csv use archived MiniCPM5 storage totals with equal layer weights. The Gemma projections "
        "below change only the 144 feed-forward matrices. They keep all other tensors and the same "
        "4K KV. The last column shows remaining graph space under the optimistic 6 GiB budget.",
        "",
        "| Gemma storage scenario | Estimated file GiB | Space for graph MiB |",
        "| --- | ---: | ---: |",
    ]
    for name, size in gemma_variants().items():
        lines.append(f"| {name} | {size / GIB:.2f} | {(6 * GIB - size - window_kv) / MIB:,.0f} |")
    lines += [
        "",
        "Even the smallest projected variant leaves less than the 1,536 MiB graph allowance.",
        "",
        "## Hypothetical Gemma FFN streaming at 8 and 12 GiB",
        "",
        "With 8K FP16 KV, 1,536 MiB runtime and two 128 MiB buffers, streaming all 48 layers’ FFN "
        f"matrices exceeds the 8 GiB machine’s budget by {-paged[8]['margin_bytes'] / MIB:.0f} MiB. At 12 GiB, "
        f"paging the first {paged[12]['streamed_layers']} layers leaves a {paged[12]['margin_bytes'] / MIB:.0f} MiB margin. "
        f"Reading {paged[12]['read_bytes_per_sweep'] / 1e9:.3f} GB per step at 4 GB/s caps serial decode at "
        f"{paged[12]['io_only_ceiling_tps']:.2f} tokens/s before compute and synchronization. Neither tier is qualified.",
        "",
        "gemma_streaming.csv varies runtime and additional unavailable RAM beyond the 4 GiB reserve. "
        "Each 16 KiB-aligned layer read preserves the pinned weights. Request bytes assume seven 512-token "
        "prefill batches and 127 decode steps for 128 outputs. Negative margins leave speed blank.",
        "",
        "## Reading the scenarios",
        "",
        "- Each scenarios.csv row models the smallest 4K-aligned text window covering prompt plus output. "
        "The first-choice columns separately show the app's larger target before live admission. "
        "For Gemma that target includes 1,024 follow-up positions before rounding, with an 8K floor and 64K cap. "
        "On 32 GiB Macs, Swift uses the same floor and cap and rounds only the current request. "
        "The plan column tests the smaller window against the physical floor, pressure and budget.",
        "- Gemma keeps FP16 KV in 40 sliding layers with 1,024 + 512 positions and eight global layers. "
        "MiniCPM5 and target-only Swift use Q8 KV. Swift keeps its index in FP16.",
        "- SSD figures in scenarios.csv are conditional arithmetic at the assumed useful bandwidth. They exclude compute, "
        "contention, page amplification, draft decoding, model loading and prefill. The first output "
        "comes from prefill, leaving one fewer decode than output tokens. An offload path for the dense "
        "weights or routed experts is outside the current product.",
        "- In scenarios.csv the best case repeats experts and omits table reads. The uniform case "
        "caches a fixed fraction of routed bytes. A required hit rate above 100% means shared "
        "matrices and table reads alone exceed the bandwidth budget. For Swift, the table estimate "
        "uses the greater of new distinct pages and a uniform page-miss estimate based on spare "
        "RAM after full main-shard residency. The eviction column gives distinct page bytes beyond "
        "that space. Blank fields are inapplicable.",
        "",
        "Reproduce with `python3 -B Scripts/simulate_mac_memory.py --output scratch/three-model-release/simulation`.",
        "",
    ]
    return "\n".join(lines)


def write_report(out):
    inputs = dict(pins=read_pins(), models=MODELS, ram_gib=RAM, pressure=PRESSURE, ssd_gb_s=SSD,
                  prompt_output=WORKLOADS, page_bytes=PAGE, gemma_matrix_bytes=GEMMA_MATRICES,
                  gemma_streaming=GEMMA_STREAMING,
                  mini_routed_bytes=MINI_ROUTED, mini_experts=MINI_EXPERTS, mini_selected=MINI_SELECTED,
                  mini_layer_expert_bytes=MINI_LAYER_BYTES, route_seed=ROUTE_SEED, route_prefill=PREFILL,
                  swift_inventory=SWIFT_INVENTORY, swift_layer_expert_bytes=SWIFT_LAYER_BYTES,
                  swift_routed_bytes=SWIFT_ROUTED, swift_shared_matrix_bytes=SWIFT_MATRICES,
                  swift_experts=SWIFT_EXPERTS, swift_selected=SWIFT_SELECTED, swift_groups=SWIFT_GROUPS,
                  swift_table_heads=SWIFT_TABLE_HEADS, swift_table_row_bytes=SWIFT_TABLE_ROW,
                  route_decode=DECODE, experimental_mini_q3=MINI_Q3, gemma_file_projections=gemma_variants())
    rows = list(matrix())
    routes = list(route_sensitivity())
    streaming = list(gemma_streaming())
    out.mkdir(parents=True, exist_ok=True)
    (out / "inputs.json").write_text(json.dumps(inputs, indent=2) + "\n")
    for name, records in [("scenarios.csv", rows), ("routing.csv", routes), ("gemma_streaming.csv", streaming)]:
        with (out / name).open("w", newline="") as file:
            writer = csv.DictWriter(file, fieldnames=list(records[0]))
            writer.writeheader()
            writer.writerows(records)
    (out / "summary.md").write_text(summary(rows, routes, streaming))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True, help="Report directory")
    args = parser.parse_args()
    write_report(args.output)
    print(args.output / "summary.md")
