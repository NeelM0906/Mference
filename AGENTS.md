# Mference

A private on-device assistant for the Mac (the SwiftUI app in `App/`) on its own
Swift and Metal inference engine. Native pinned checkpoints: Qwen 3.6
35B-A3B, Maple Preview, Qwen 3.8 27B, MiniCPM5-2B, MiniCPM5-1B (the vendor's
MLX 4-bit conversion), and Inkling 2 Mini (the Unsloth UD-Q4_K_XL GGUF, every
tensor copied unchanged). The shared core and KV
cache stay resident; routed experts stream from SSD per token. Qwen 3.8 27B
and both MiniCPM5 sizes are dense and fully resident. Inkling 2 Mini keeps its looped
core's experts resident and stages the rest on 32 to 47 GB Macs, and holds
every layer from 48 GB; it is offered on Macs with 32 GB or more. Through the `MferenceEngine` library, the app and `MferenceServer --library`
run GGUF models with llama.cpp linked in-process: Qwen3.5-4B (Unsloth
UD-Q4_K_XL, the product's Quick model), Qwen3.8-27B (ISTA-DASLab
GSQ-RCO IQ3_S, Deep), Ternary Bonsai 2.5 27B (PrismML, stock `Q2_0`) and
Qwen4-35B-A3B (Unsloth UD-IQ3_S, two files), the last three with MTP draft
decoding, and MiniCPM5 15B-A2.5B (bartowski Q4_K_M, llama.cpp's
`minicpm5_moe`, fully resident). The app offers nine models: Quick, Deep,
Bonsai, MiniCPM5 15B, Qwen 4 (32 GB and up, in Qwen 3.6's place), MiniCPM5 2B,
MiniCPM5 1B, Maple and Inkling 2 Mini (32 GB and up). The engine's product
catalog, and so `MferenceServer --library`, also keeps Qwen 3.6; see
[the engine](docs/ENGINE.md).

## Scope

Make only the changes the user asks for, and keep them surgical. Do not start
optimization work, refactors, or new model ports on your own initiative. The
model-run safety rules below always apply, whatever the task.

## Layout and commands

`Sources/Mference/` is the runtime and kernels; `Sources/MferenceRepack/`,
`Sources/MferenceCLI/`, and `Sources/MferenceServer/` contain the installer,
CLI, and loopback server; `Sources/MferenceEngine/` is the engine API and
`Sources/LlamaCpp/` the vendored llama.cpp. The root products are `Mference`,
`MferenceEngine`, `MferenceRepackCore` (the installer's library, for in-process
installs), `MferenceRepack`, `MferenceCLI`, and `MferenceServer`; the Mac app
is its own package in `App/`. `Tests/` contains focused public tests;
`docs/` contains the engine, server, runtime-control, benchmark-protocol and
family-contract references.

```bash
swift build -c release
swift run -c release MferenceRepack --model qwen36 --output scratch/qwen36.gturbo
swift run -c release MferenceRepack --model qwen36 --output scratch/qwen36.gturbo --resume
swift run -c release MferenceCLI \
  --model scratch/qwen36.gturbo \
  --prompt "The capital of France is" \
  --max-new 64
```

The installer streams each pinned checkpoint without staging the full source.
Inkling 2 Mini (`--model inkling2mini`) reads one pinned file,
`unsloth/Inkling-2-Mini-GGUF` at commit
`45fd08764f2b0bf16b03a5483a80e5c7aaec8772`,
`Mainline_Support/Inkling-2-Mini-UD-Q4_K_XL.gguf_file` (17,629,760,736 bytes,
SHA-256 `e64276656f072e9b2197a61723667cbdb71da66a716ffd966e572c21088f3cd3`),
and copies every tensor unchanged; `--local-gguf <file>` installs from a local
copy of that file after checking its size and SHA-256.
Set `HF_TOKEN` only if requested. Source reads range from ~0.6 GB (MiniCPM5-1B) up
to the vendor BF16 repo that the `qwen36original` control install reads,
producing installs from ~0.6 GB to ~20 GB; check disk before installing.
Retired families (Gemma 4 and its QAT install, DeepSeek-V4-Flash,
Inkling-Small, GLM-5.3-Flash, Flint, Qwen3.8-Flash-Next and its Unsloth GGUF,
Swift-Qwen3.8) live only in git history at `mference-app` `8ff588c`; this
runtime no longer loads their installs.
Cancellation preserves verified completed ranges; continue with `--resume` or
remove them with `--discard-partial`.

## Models and the library

Install directories take the family's own label (`qwen36.gturbo`,
`qwen38.gturbo`, `minicpm5.gturbo`, `minicpm5-1b.gturbo`, and so on for the labels
`MferenceRepack --help` lists), but detection goes by each directory's own
manifest, not its name. `MferenceServer --library`
scans the library roots — the `Mference.libraryRoot` default if set,
`~/llm-models`, the package checkout's `scratch/`, and
`~/Library/Application Support/Mference` — plus `~/llm-models/gguf` for GGUF
files, and serves the product models it finds there (every runnable
install with `--catalog all`). The CLI and a non-library
server take an explicit `--model` path; that selection also persists via
`defaults write Mference model qwen36` (or `MFERENCE_MODEL` in the
environment). By default the CLI and the server check the expert pool against
the install receipt's sizes when that receipt validates, and hash it on first
touch otherwise; `--verify full-sha256` always hashes, and
`--verify trusted-receipt` requires the receipt.

## Local server

Follow the [server guide](docs/OPENAI_SERVER.md) for launch commands, health
checks, client setup, prompt reuse, tool loops, and supported API behavior.
Its opt-in `--library` mode serves every installed product model from that one
process, swapping the resident model in place.
Apply the model-process checks below first; never start a second model process
or terminate an existing one.

Keep the server on its default `127.0.0.1` binding unless the user explicitly
asks for `--bind tailnet` and intends the Tailnet ACL to be the access
boundary. It has no application-level authentication or TLS, so never bind it
to a wildcard interface or expose it through a proxy or tunnel. A tool call
from the local model never bypasses the client's normal permission policy. Keep
the execution session alive while the server is needed, and stop only a server
you launched.

## Test rules

Before a model run, require macOS 26+, Swift 6.2+, enough disk, acceptable
`memory_pressure -Q`, a completed install of the model the run needs, and no
process from `pgrep -fl 'MferenceServer|MferenceCLI|MferencePackageTests|swiftpm-testing-helper|mlx_lm|mlx-lm'`.
If a check fails, inform the user and stop; do not terminate apps or delete or
reinstall a model.

Run package tests through `Scripts/test.sh`. Real-model regression suites are
env-gated (for example `MFERENCE_QWEN36_GTURBO`) and skip without the gate.
Run only one server, CLI, or model-using test at a time.

For performance results, build release once and follow the [community
benchmark guide](docs/COMMUNITY_BENCHMARKS.md) exactly. Do not enable
experimental controls or profiling.

Do not download a full checkpoint, duplicate a `.gturbo` model, create a
worktree, or purge caches just to run tests.

Report the commit, hardware and RAM, macOS, Swift version, exact command, exit
code, complete timing footer or error, and every protocol deviation. Treat
results as measurements, not performance ceilings.

## UI

The SwiftUI Mac app in `App/` is the only Mference UI; Open WebUI support was
removed. The app links the engine in-process and owns the one resident model,
so never run a server or CLI model alongside it. App-specific rules (including
that app work never loads a real model) are in [CLAUDE.md](CLAUDE.md).
Runtime controls and their defaults are in
[Runtime controls](docs/RUNTIME_CONTROLS.md).
