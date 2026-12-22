# Compare two GGUF engine builds

Use this protocol to find out how an engine change affects **the same answer**
on one Mac. The [community benchmark](COMMUNITY_BENCHMARKS.md) covers the
native CLI. The three assistant models run through the shared GGUF engine
in MferenceServer. The test sends requests to a temporary loopback listener.
It never launches the Mac app or drives account actions.

## Stage both builds

Start with two trusted source revisions on the same Mac. Record their full
commit IDs, any changes and the commands used. For source archives, verify
each supplied checksum list and keep both JSON manifests. The runner records
Git provenance in `invocation.json` only for its own checkout. It rejects
builds with identical server and Metal resource hashes, even across commits.

Build once in each source directory. Use the same Swift, SDK, Metal
compiler and release flags for both sides. Run the following in the
candidate directory with the control path set to a previously built
source directory. For precompiled comparisons,
set `MFERENCE_METAL_TOOLS` using the [Metal checks](ENGINE.md#metal-prefill-and-memory-checks).

```sh
swift build -c release --force-resolved-versions --product MferenceServer
control=/path/to/control
tools="$MFERENCE_METAL_TOOLS"
unset MFERENCE_METAL_TOOLS
python3 -B Scripts/stage_gguf.py --products "$control/.build/release" \
  --verifier "$control/App/Scripts/VerifyMetalLibrary.swift" \
  --metal-tools "$tools" --out scratch/paired/control
python3 -B Scripts/stage_gguf.py --metal-tools "$tools" --out scratch/paired/candidate
```

The comparison rejects all exported `MFERENCE_`, `LLAMA_` and `GGML_`
settings, including the compiler path. The commands above keep the path
in a shell variable for staging.

Each staging directory must be new. It holds the server, resource bundles
and a digest inventory. For a packaged build you may replace
`--metal-tools "$tools"` with `--compiled-resources /path/to/Mference.app/Contents/Resources`
from the corresponding revision. Staging checks the Metal sources and runs
the selected revision's verifier. Some checks require a tensor-capable Mac.
For runtime compilation use `--source-only` on both builds, omitting
`--verifier`. Report the choice. Keep installed apps and weights untouched.

## Run one model at a time

Use a Mac with macOS 26 or newer, Swift 6.2 or newer, normal memory
pressure, at least 16 GiB free disk, AC power and low power mode disabled.
Close any running Mference app or inference service before starting.
Keep package tests, builds, profilers and engine overrides out of the run.
The runner checks the model's size and SHA-256 against
[ProductWeights.swift](../Sources/MferenceEngine/ProductWeights.swift).
It reads an existing install from `~/llm-models/gguf` or `--library PATH`.

| Selector | Checkpoint | Minimum RAM |
| --- | --- | ---: |
| `gemma` | Gemma 4 12B Mference R4 Q4_K_M | 16 GiB |
| `mini` | MiniCPM5 15B-A2.5B Q4_K_M | 16 GiB |
| `swift` | Swift-Qwen4 35B-A3B IQ2_S with its pinned table | 32 GiB |

```sh
python3 -B Scripts/gguf_pair.py \
  --control scratch/paired/control --candidate scratch/paired/candidate \
  --model gemma --rounds 4 --sampling greedy --complete \
  --out scratch/paired/gemma-greedy
```

Repeat in a new output directory with `--sampling default` for temperature
0.8, top-k 40, top-p 0.95, min-p 0.05 and seed 2847. Keep those results
separate. Each side starts a fresh process with prompt caching disabled.
The script alternates which build runs first.
One short warm-up precedes [chat and document synthesis](benchmark-prompts/real-generation-v1/)
and [email, meeting and file tasks](benchmark-prompts/everyday-v1/).

`--complete` allows up to 2,048 generated tokens per case and rejects
any answer that hits the cap. Without it, fixed shorter caps make exploratory
runs quicker. A capped answer cannot demonstrate task completion. A
natural stop alone cannot demonstrate correctness. Read the answers and
check them against the sources, including dates, amounts and attribution.

## Compare the app’s memory settings

Pass `--app-gguf` to the comparison command to use the same adaptive
GGUF memory policy as the Mac app. Swift-Qwen4 comparisons always use
this policy. Gemma and MiniCPM5 use a fixed 8,192-token context when
you omit the flag. Keep the two policies in separate output directories.

Both servers need to support `--app-gguf` for an adaptive comparison.
The server advertises 32,768 tokens for these GGUFs. The live allocation
can be smaller and grow between requests. The engine resolves KV precision
per model and disables the draft for Swift-Qwen4 on the 32 GiB tier.
The requests still travel over loopback. The test excludes app rendering,
file extraction, external tools and account access.

## Check MiniCPM5 batch boundaries

Use the two release directories and the same safety checks as above.
Run this separately from speed measurements.

```sh
python3 -B Scripts/gguf_pair.py \
  --control scratch/paired/control --candidate scratch/paired/candidate \
  --model mini --app-gguf --rounds 1 --complete --mini-boundaries \
  --out scratch/paired/mini-boundaries
```

The 21 prompts use the same three service tickets in different excerpts
of the orders file. A short divider fixes the input length under the
pinned tokenizer. The runner checks the actual fresh token count, requires
a complete greedy answer below 384 tokens and compares the full text and
completion count. It writes `boundaries.json` with the differing lengths
and exits unsuccessfully on any difference. This check uses one pair
without warm-up and produces no aggregate speed result. Read the answers
to check ticket facts separately. Matching replies alone cannot identify
the physical width selected on the device.

## Read the receipts

Check the exit code and each side's `setup.json` first. Keep the invocation,
request and response JSON, model and binary digests, timing footers, host
details, power, pressure, swap and every protocol deviation. Review local
paths and logs for private information before sharing.

The runner rejects cached tokens and missing or invalid timing data.
It reports a speedup only when all answers, token counts and stop reasons
match on both sides and across rounds. Inspect `pairs.json` for mismatches.
`report.json` includes per-case results. For the whole workload the runner
sums each phase's durations across cases, divides control by candidate,
then reports the median and range of the paired ratios. Raw rates use
total tokens divided by total phase time within each run. The medians
of those rates need not have the same ratio.

Report prefill and decode separately. Time to first visible text and wall
time include the client stream. The warm-up includes model startup and is
excluded. Before and after each request the runner sums the other
processes' CPU percentages from `ps`. One busy core is roughly 100%.
The sums are snapshots and can exceed 100%. Check whether background
load favors one side. Keep noisy rounds visible.

The server's resident size and lifetime counters are read after each
request. Disk bytes include startup and warm-up. They count reads
charged to the process by macOS, which can exclude cached pages.
Process footprint can omit mapped weights and shared GPU buffers.
Report both resident and peak physical memory. Results from one physical
Mac apply to the measured configuration only.
