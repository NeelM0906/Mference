# Contributing

Mference welcomes focused fixes, documentation improvements, and
benchmark reports from Apple Silicon Macs.

## Before opening a change

- The floor is macOS 26 and Swift 6.2. Metal 4 tensor-ops code must stay
  behind `__HAVE_TENSOR__` in the shaders, with a working fallback path for
  GPUs that cannot build the tensor pipelines.
- Preserve the bounded-memory model path. Never load a complete checkpoint,
  shard, or large model tensor into Swift heap memory.
- Keep public runtime controls limited to those documented in
  [Runtime controls](docs/RUNTIME_CONTROLS.md).
- Add or update a focused test for behavior changes.

Run the release build, serial tests, and Markdown link check:

```bash
swift build -c release
Scripts/test.sh
LANG=en_US.UTF-8 ruby Scripts/check_markdown_links.rb
```

The full gate list for each kind of change is in
[PR_Requirement.md](PR_Requirement.md#7-gates).

These checks do not download or load the model. For a real-model change, also
report the prompt, generated token count, output, timing footer, Mac model,
memory, macOS version, Swift version, and any protocol change.

## Benchmark reports

Use [paired GGUF measurements](docs/GGUF_BENCHMARKS.md) for assistant
engine changes and the [community protocol](docs/COMMUNITY_BENCHMARKS.md)
for native CLI results. Review all captured files before sharing them.
Remove personal paths and unrelated process details.

## Pull requests

Keep each pull request narrow. Explain the behavior change, tests run, and any
remaining limitation. [PR_Requirement.md](PR_Requirement.md) is the full bar a
pull request must meet before review: scope, gates, independent review, and
the description. By contributing, you agree that your work is licensed
under the repository's [MIT License](LICENSE). Portions derived from
TurboFieldfare remain under the [Apache License 2.0](LICENSE-APACHE); see
[THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
