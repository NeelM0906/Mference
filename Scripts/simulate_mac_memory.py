#!/usr/bin/env python3
"""Offline Mac memory and SSD scenarios. Reads source pins, never weights or live hardware.

The pin-specific inputs below come from GGUF metadata and tensor directories.
Part one of Swift IQ2_S was unavailable for a directory audit. Do not infer
its active expert bytes from another Qwen quantization.
"""
import argparse
from collections import OrderedDict
import csv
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
MINI_EXPERTS, MINI_SELECTED = 160, 16
# Bytes per expert in layers 1...27, summed over the routed tensors' last
# dimension in the pinned Q4 tensor directory. Layer 0 is dense.
MINI_LAYER_BYTES = (2_310_144,) * 2 + (2_170_880,) * 2 + (2_039_808,) * 2 + (1_769_472,) * 20 + (3_088_384,)
MINI_ROUTED = sum(MINI_LAYER_BYTES) * MINI_EXPERTS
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


def table_bytes(rows):
    """Expected distinct 16 KiB pages with independent lookups and no eviction."""
    pages = math.ceil(AUDIT["swiftQwen4Table"][0] / PAGE)
    return round(-pages * PAGE * math.expm1(16 * rows * math.log1p(-1 / pages)))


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
        first = min(65536, max(8192, followup))
    capacity = max(0, budget - kv - graph)
    plan = ("below-floor" if ram_gib < floor else "pressure" if pressure != "normal"
            else "over-budget" if needed > budget else "within-budget")
    # The first output is sampled from prefill logits. Each subsequent
    # output requires one serial target evaluation in this no-draft model.
    steps = output - 1
    active = uniform_hit = required_hit = touched = None
    table = prefill_table = 0
    if model == "gemmaR4":
        # Every dense matrix must be visited per serial token. Ignore all
        # other weights and overhead in this optimistic lower bound on reads.
        best = stream = max(0, GEMMA_MATRICES - capacity)
    elif model == "miniCPM15":
        active = MINI_ROUTED // MINI_EXPERTS * MINI_SELECTED
        hot = min(MINI_ROUTED, max(0, capacity - (pin - MINI_ROUTED)))
        best = max(0, active - hot)  # same experts every token
        uniform_hit = hot / MINI_ROUTED
        stream = active * (1 - uniform_hit)
        required_hit = max(0, 1 - ssd_gb_s * 1e9 / (12 * active))
        touched = 1 - (1 - MINI_SELECTED / MINI_EXPERTS) ** prompt
    else:
        prefill_table = table_bytes(prompt)
        table = table_bytes(prompt + steps)
        # Unknown IQ2_S main-shard misses must not be reported as zero.
        best = stream = None
        if pin <= capacity:
            best = 0
            stream = (table - prefill_table) / steps if steps else 0
    return dict(model=model, ram_gib=ram_gib, pressure=pressure, ssd_gb_s=ssd_gb_s,
                prompt=prompt, output=output, context=positions, plan=plan, budget_bytes=budget,
                first_choice_context=first, first_choice_bytes=pin + graph + kv_bytes(model, first),
                pin_bytes=pin, kv_bytes=kv, graph_allowance_bytes=graph, resident_bytes=needed,
                budget_gap_bytes=max(0, needed - budget), active_expert_bytes=active,
                uniform_hit=uniform_hit, hit_needed_at_12_tps=required_hit, prefill_expert_fraction=touched,
                table_cold_bytes=table, table_prefill_bytes=prefill_table,
                table_eviction_bytes=max(0, table - max(0, budget - needed)),
                best_stream_bytes_per_decode=best, stream_bytes_per_decode=stream,
                decode_io_s=None if stream is None else stream * steps / (ssd_gb_s * 1e9))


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


def synthetic_routes(pattern, layer):
    """Generate full top-16 selections, without replacement within each token."""
    rng = random.Random(ROUTE_SEED + layer)
    pool = range(MINI_EXPERTS)
    previous = []
    for _ in range(PREFILL + DECODE):
        if pattern == "12 of 32 favored":
            chosen = rng.sample(range(32), 12) + rng.sample(range(32, MINI_EXPERTS), 4)
        elif pattern == "uniform" or not previous:
            chosen = rng.sample(pool, MINI_SELECTED)
        else:
            keep = int(pattern.split()[-1])
            other = sorted(set(pool).difference(previous))
            chosen = rng.sample(previous, keep) + rng.sample(other, MINI_SELECTED - keep)
        yield chosen
        previous = chosen


def route_sensitivity():
    """Test four assumed locality patterns against a per-layer LRU cache on 8 GiB."""
    profiles = []
    for quant, pin, routed in [("Q4_K_M", AUDIT["miniCPM15"][0], MINI_ROUTED),
                               ("Q3_K_M", MINI_Q3["size"], MINI_Q3["routed"])]:
        # Q3 has an aggregate receipt only. Weight its layers equally.
        sizes = MINI_LAYER_BYTES if quant == "Q4_K_M" else (routed / MINI_EXPERTS / 27,) * 27
        for budget in (4, 6):
            room = budget * GIB - 1536 * MIB - kv_bytes("miniCPM15", 4096) - (pin - routed)
            slots = min(MINI_EXPERTS, room // (routed // MINI_EXPERTS))
            profiles.append((quant, budget, slots, sizes))
    for pattern in ("uniform", "12 of 32 favored", "repeat 12", "repeat 14"):
        hits = [0.0] * len(profiles)
        for layer in range(27):
            selections = list(synthetic_routes(pattern, layer))
            for index, (_, _, slots, sizes) in enumerate(profiles):
                cache = OrderedDict()
                for step, selected in enumerate(selections):
                    # Count all hits before evicting. Keep every current
                    # selection and drop the least recently used older IDs.
                    for expert in selected:
                        if expert in cache:
                            if step >= PREFILL:
                                hits[index] += sizes[layer]
                            cache.move_to_end(expert)
                        else:
                            cache[expert] = None
                    while len(cache) > slots:
                        cache.popitem(last=False)
        for (quant, budget, slots, sizes), hit_bytes in zip(profiles, hits):
            active = MINI_SELECTED * sum(sizes)
            stream = active - hit_bytes / DECODE
            yield dict(quant=quant, budget_gib=budget, synthetic_routes=pattern,
                       cached_per_layer=slots, hit_rate=hit_bytes / (active * DECODE),
                       stream_bytes_per_decode=stream, required_gb_s_at_12_tps=12 * stream / 1e9)


def summary(rows, routes):
    gemma = scenario("gemmaR4", 8)
    mini = scenario("miniCPM15", 8)
    window_kv = gemma["kv_bytes"]
    gemma_gib = (gemma["pin_bytes"] + window_kv) / GIB
    reads = gemma["stream_bytes_per_decode"] / 1e9
    graph = gemma["graph_allowance_bytes"]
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
        "| Model | Minimum 4K resident GiB | First choice | First choice GiB | Normal-pressure tiers within plan |",
        "| --- | ---: | ---: | ---: | --- |",
    ]
    for model, (name, _, _) in MODELS.items():
        row = scenario(model, 32)
        tiers = [str(gib) for gib in RAM if scenario(model, gib)["plan"] == "within-budget"
                 and row["first_choice_bytes"] <= scenario(model, gib)["budget_bytes"]]
        lines.append(f"| {name} | {row['resident_bytes'] / GIB:.2f} | {row['first_choice_context']:,} "
                     f"| {row['first_choice_bytes'] / GIB:.2f} | {', '.join(tiers)} GiB |")
    lines += [
        "",
        "The planning budget leaves the larger of 4 GiB or one quarter of RAM free. Warning or critical "
        "pressure blocks a new allocation. Graph and scratch allowances are 1.5 GiB for Gemma and "
        "MiniCPM5 and 2.5 GiB for Swift. The engine also checks available RAM and Metal capacity. "
        "A resize may need both contexts. The Swift table is separate.",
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
        "**Swift-Qwen4.** The 14.02 GB main shard alone rules out a resident 8 GiB configuration. "
        "The 11.52 GB lookup table supplies 16 rows of 72 bytes per token. Independent uniform lookups "
        f"touch about {table_bytes(4096) / GIB:.2f} GiB of cold pages for 4,096 positions and "
        f"{table_bytes(32768) / GIB:.2f} GiB for 32,768. Actual page faults depend on locality and "
        "eviction. The IQ2_S main shard's expert traffic is unknown.",
        "",
        "## Separate 8 GiB experiments",
        "",
        "**Try exact MiniCPM5 Q4 expert caching first.** It can preserve the selected experts and "
        "weight values. Whether the cache would be useful depends on locality. The table below models "
        "an LRU cache in each layer, with no dropped experts. No measured routing trace was available. "
        f"Each synthetic layer warms on {PREFILL} tokens and then processes {DECODE} decode steps.",
        "",
        "| Synthetic selection | Engine budget | Experts cached per layer | Routed bytes hit | SSD GB/s at 12 tokens/s |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    for row in routes:
        if row["quant"] == "Q4_K_M":
            lines.append(f"| {row['synthetic_routes']} | {row['budget_gib']} GiB | {row['cached_per_layer']} "
                         f"| {row['hit_rate']:.1%} | {row['required_gb_s_at_12_tps']:.2f} |")
    lines += [
        "",
        "‘12 of 32 favored’ takes 12 IDs from a fixed group of 32 and four from the other 128. "
        "‘Repeat’ keeps that many of the previous 16 IDs and selects the rest from the other 144. "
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
        "Even the smallest projected variant leaves less than the 1,536 MiB graph allowance. "
        "Neither smaller windows alone nor a CPU placement change makes the pinned Gemma feasible.",
        "",
        "## Reading the scenarios",
        "",
        "- Each CSV row models the smallest 4K-aligned text window covering prompt plus output. "
        "The first-choice columns separately show the app's larger target before live admission. "
        "For Gemma that target includes 1,024 follow-up positions before rounding, with an 8K floor and 64K cap. "
        "The plan column tests the smaller window against the physical floor, pressure and budget.",
        "- Gemma keeps FP16 KV in 40 sliding layers with 1,024 + 512 positions and eight global layers. "
        "MiniCPM5 and target-only Swift use Q8 KV. Swift keeps its index in FP16.",
        "- SSD figures are conditional arithmetic at the assumed useful bandwidth. They exclude compute, "
        "contention, page amplification, draft decoding, model loading and prefill. The first output "
        "comes from prefill, leaving one fewer decode than output tokens. An offload path for the dense "
        "weights or routed experts is outside the current product.",
        "- For MiniCPM5, best case repeats the same experts. The uniform case holds a fixed expert set. "
        "For Swift, only table reads are estimated when the main shard fits. Blank fields mean unknown "
        "or inapplicable. Table bytes approximate distinct 16 KiB pages without eviction or row crossings. "
        "The eviction column gives the portion beyond spare RAM.",
        "",
        "Reproduce with `python3 -B Scripts/simulate_mac_memory.py --output scratch/three-model-release/simulation`.",
        "",
    ]
    return "\n".join(lines)


def write_report(out):
    inputs = dict(pins=read_pins(), models=MODELS, ram_gib=RAM, pressure=PRESSURE, ssd_gb_s=SSD,
                  prompt_output=WORKLOADS, page_bytes=PAGE, gemma_matrix_bytes=GEMMA_MATRICES,
                  mini_routed_bytes=MINI_ROUTED, mini_experts=MINI_EXPERTS, mini_selected=MINI_SELECTED,
                  mini_layer_expert_bytes=MINI_LAYER_BYTES, route_seed=ROUTE_SEED, route_prefill=PREFILL,
                  route_decode=DECODE, experimental_mini_q3=MINI_Q3, gemma_file_projections=gemma_variants())
    rows = list(matrix())
    routes = list(route_sensitivity())
    out.mkdir(parents=True, exist_ok=True)
    (out / "inputs.json").write_text(json.dumps(inputs, indent=2) + "\n")
    for name, records in [("scenarios.csv", rows), ("routing.csv", routes)]:
        with (out / name).open("w", newline="") as file:
            writer = csv.DictWriter(file, fieldnames=list(records[0]))
            writer.writeheader()
            writer.writerows(records)
    (out / "summary.md").write_text(summary(rows, routes))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True, help="Report directory")
    args = parser.parse_args()
    write_report(args.output)
    print(args.output / "summary.md")
