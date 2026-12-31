# Mference

A private on-device assistant for Apple silicon Macs. The SwiftUI app
in `App/` and `MferenceServer` share five models via `MferenceEngine`.
Gemma 4 12B Mference R4 Q4_K_M is the default on 16 GiB+ Macs, with
its F16 image encoder. MiniCPM5 15B-A2.5B Q4_K_M is optional (16 GiB
minimum). Swift-Qwen4 35B-A3B IQ2_S with its companion table is
available from 32 GiB; the table is demand-paged separately from the
routed experts. Pico (IFM K2-Horizon 3.7B Pareto Q5_K_M) is available
from 8 GiB. Muse (Muse-Glimmer 1.5 30B Exact-QAD 2.5bpw) is an optional
text model from 32 GiB. All five run the in-process llama.cpp backend with
Mference's Metal kernels. See [the engine](docs/ENGINE.md).

These five are the only supported models. Beside them the app uses one
small search model for Find and speech models for Notes. For measurements
see [the paired protocol](docs/GGUF_BENCHMARKS.md).

## Scope

Make only the changes the user asks for, and keep them surgical. Do not start
optimization work, refactors, or new model ports on your own initiative. The
model-run safety rules below always apply, whatever the task.

## Layout and commands

`Sources/MferenceEngine/` is the engine API, `Sources/LlamaCpp/` the vendored
llama.cpp with Mference's Metal kernels, `Sources/Mference/` the tokenizer,
tool-call decoding and memory budget they share, and `Sources/MferenceServer/`
the loopback server. The root products are `Mference`, `MferenceEngine` and
`MferenceServer`; the Mac app is its own package in `App/`. `Tests/` contains
focused public tests; `docs/` contains the engine, server, runtime-control and
benchmark-protocol references.

```bash
swift build -c release
.build/release/MferenceServer --list-models
```

The native Swift and Metal engine, its CLI and installer, and every other
model were removed on 2026-12-27. They live only in git history, and this
runtime does not load their `.gturbo` installs.

## Models and the library

The app downloads the models under Settings › Models, and the offline
installer carries Gemma. `MferenceServer` scans the library roots — the
`Mference.libraryRoot` default if set, `~/llm-models`, the package checkout's
`scratch/`, and `~/Library/Application Support/Mference` — plus
`~/llm-models/gguf`, and serves the supported models it finds there by exact
file name.

## Local server

Follow the [server guide](docs/OPENAI_SERVER.md) for launch commands, health
checks, client setup, prompt reuse, tool loops, and supported API behavior.
It serves every installed model from that one process, swapping the resident
model in place.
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
process from `pgrep -fl 'MferenceServer|MferencePackageTests|swiftpm-testing-helper|mlx_lm|mlx-lm'`.
If a check fails, inform the user and stop; do not terminate apps or delete or
reinstall a model.

Run package tests through `Scripts/test.sh`. Real-model regression suites are
env-gated (for example `MFERENCE_EMBEDDING_GGUF`) and skip without the gate.
Run only one server or model-using test at a time.

For performance results, build release once and follow the [paired GGUF
protocol](docs/GGUF_BENCHMARKS.md) exactly. Do not enable
experimental controls or profiling.

Do not download a full checkpoint, duplicate a model, create a
worktree, or purge caches just to run tests.

Report the commit, hardware and RAM, macOS, Swift version, exact command, exit
code, complete results or error, and every protocol deviation. Treat
results as measurements, not performance ceilings.

## UI

The SwiftUI Mac app in `App/` is the only Mference UI; Open WebUI support was
removed. The app links the engine in-process and owns the one resident model,
so never run a server alongside it. App-specific rules (including
that app work never loads a real model) are in [CLAUDE.md](CLAUDE.md).
Runtime controls and their defaults are in
[Runtime controls](docs/RUNTIME_CONTROLS.md).

## Offstage CI

For Mac UI PRs, check the Offstage result and replay for the current commit.
Use the [Mac harness flows](App/docs/UI_HARNESS.md#offstage-ci). If automatic
selection missed the change on a same-repository PR, request a focused check with a new
`/offstage` PR comment describing the action and visible outcome. Report the
flow and verdict alongside the regular CI checks. Neutral, missing, stale and
inconclusive results leave that behavior unverified. Reproduce it locally
with the same fixture and report any gap. Never use a scripted reply as
evidence of model quality.
