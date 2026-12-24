# Contribute a benchmark result

For the assistant’s Gemma 4 R4, MiniCPM5 15B or Swift-Qwen4 GGUFs, use the
[paired server protocol](GGUF_BENCHMARKS.md). Keep results from those builds
separate from this native CLI series.

Mference's community benchmark uses three chat-framed generation cases:
a short explanation, a medium design review, and a long document synthesis.
They exercise different prompt lengths and require coherent text that reaches
the end of the model turn. A repeating calibration prompt is not a valid speed
result because repeated expert choices can make decode artificially fast.

The frozen prompts are in
[`benchmark-prompts/real-generation-v1/`](benchmark-prompts/real-generation-v1/).
Runs use fixed sampling settings and seeds: temperature `0.2`, Top-K
`64`, Top-P `0.95`, a 4,096-token context, and up to 1,024 generated tokens.
The commands pass `--verify full-sha256`, so every run hashes the expert files
on first touch inside its prefill, as the recorded baselines did when that was
the CLI default.

## Prepare the Mac

For a source release, check the tarball and JSON manifest against the
supplied checksums before extracting. Record the manifest's commit,
archive SHA-256 and any local edits in your report.

This series requires the native Qwen 3.6 install at `scratch/qwen36.gturbo`.
The Mac installer supplies Gemma GGUF. If you need Qwen 3.6, check disk
space and use the [`MferenceRepack --model qwen36` instructions](../AGENTS.md#layout-and-commands).
Reuse an existing install when available.

Follow the [model preflight](../AGENTS.md#test-rules), connect a laptop to
power, turn off Low Power Mode, quit other demanding apps and build the
release CLI.

```bash
swift build -c release --force-resolved-versions --product MferenceCLI
```

Confirm that no other model process is running:

```bash
pgrep -fl 'MferenceServer|MferenceCLI|MferencePackageTests|swiftpm-testing-helper|mlx_lm|mlx-lm|/Contents/MacOS/Mference($| )|MferenceMac'
```

Continue only when that command prints nothing.

## Record the machine

```bash
mkdir -p benchmark-results/system benchmark-results/warmup benchmark-results/measured
{
  if [ -e .git ]; then
    git status --short
    git rev-parse HEAD
  fi
  sw_vers
  swift --version
  system_profiler SPHardwareDataType |
    awk -F': ' '/Model Name|Model Identifier|Chip|Total Number of Cores|Memory/ { print $1 ": " $2 }'
  shasum -a 256 scratch/qwen36.gturbo/manifest.json
  shasum -a 256 docs/benchmark-prompts/real-generation-v1/*.json
} 2>&1 | tee benchmark-results/system/system.txt
```

Review the system file before sharing it. The filtered hardware command omits
the serial number and hardware UUID.

## Run the cases

Run one discarded warmup for each case:

```bash
for case_seed in \
  short-explanation:20260721 \
  medium-review:20260722 \
  long-synthesis:20260723; do
  case_id="${case_seed%%:*}"
  seed="${case_seed##*:}"
  .build/release/MferenceCLI \
    --model scratch/qwen36.gturbo \
    --messages-file "docs/benchmark-prompts/real-generation-v1/${case_id}.json" \
    --verify full-sha256 \
    --max-new 1024 \
    --max-context 4096 \
    --temperature 0.2 \
    --top-k 64 \
    --top-p 0.95 \
    --seed "$seed" \
    > "benchmark-results/warmup/${case_id}.stdout" \
    2> "benchmark-results/warmup/${case_id}.stderr"
done
```

Then run the three measured cases in fresh processes:

```bash
for case_seed in \
  short-explanation:20260721 \
  medium-review:20260722 \
  long-synthesis:20260723; do
  case_id="${case_seed%%:*}"
  seed="${case_seed##*:}"
  .build/release/MferenceCLI \
    --model scratch/qwen36.gturbo \
    --messages-file "docs/benchmark-prompts/real-generation-v1/${case_id}.json" \
    --verify full-sha256 \
    --max-new 1024 \
    --max-context 4096 \
    --temperature 0.2 \
    --top-k 64 \
    --top-p 0.95 \
    --seed "$seed" \
    > "benchmark-results/measured/${case_id}.stdout" \
    2> "benchmark-results/measured/${case_id}.stderr"
done

grep -h '^\[stop=' benchmark-results/measured/*.stderr |
  tee benchmark-results/summary.txt
```

Every measured footer must say `stop=endOfTurn`. Read the three output files as
well: reject the result if an answer loops, repeats a block, or ends incomplete.
Report the prompt and generated token counts from each footer because different
output tokens create a different routing workload.

## Report the result

Open an issue titled `Benchmark: <chip>, <memory>, <macOS version>` and include:

- `benchmark-results/system/system.txt`;
- `benchmark-results/summary.txt`;
- the three measured stdout and stderr files;
- energy mode, whether the Mac was connected to power, and any other active
  workload; and
- any output-quality problem or protocol change.

Compare rows only when the case, prompt tokens, generated tokens, settings, and
stop reason match.
