# MferenceEngine

`MferenceEngine` is the library between the runtime and its clients. It lists
the models the product offers, keeps exactly one of them loaded, and runs
chat requests on it. The models are GGUF files, run by llama.cpp linked
in-process with Mference's Metal kernels. Both the SwiftUI app and
`MferenceServer` use this API.

```
MferenceServer (OpenAI API)   ·   SwiftUI app
        │                          │
        └────────── MferenceEngine ┘
   EngineCatalog   which models exist, by stable ID
   EngineHost      one resident model, one request at a time
   EngineModel     prepare (render) → generate (stream) → completion
     └─ LlamaBackend    libllama
```

This page covers the public API, the identifiers, and the lifecycle. Server
behaviour is in [OPENAI_SERVER.md](OPENAI_SERVER.md).

## Models and identifiers

The Mac app and `MferenceServer` share
[`EngineProductSlot.shipping`](../Sources/MferenceEngine/EngineTypes.swift).
Only these five models are supported. Each uses the in-process GGUF
backend and the chat template stored in its main file.

| Public ID | Architecture | Files | Memory floor |
| --- | --- | --- | --- |
| `gemma4-12b-mference-v2-r4-q4_k_m` | `gemma4` | Mezzo 12B (Gemma 4 R4) Q4_K_M plus the matching F16 image encoder | 16 GiB |
| `minicpm5-15b-a2.5b-q4_k_m` | `minicpm5_moe` | Q4_K_M | 16 GiB |
| `swift-qwen4-35b-a3b-iq2_s` | `qwen4exp` | IQ2_S weights and the companion table | 32 GiB |
| `k2-horizon-3.7b-pareto-q5_k_m` | `k2-horizon` | Pico (IFM K2-Horizon 3.7B Pareto Q5_K_M) | 8 GiB |
| `muse-glimmer-1.5-30b-exact-qad-2.5bpw` | `muse-glimmer` | Alto (Muse-Glimmer 1.5 30B · Exact-QAD 2.5bpw) | 32 GiB |

[ProductWeights.swift](../Sources/MferenceEngine/ProductWeights.swift) pins
the exact names, byte counts and SHA-256 digests. The app
downloads each of them only after approval. The offline installer also
carries the first model and encoder. The decoder retains historical IDs so earlier
transcripts can still describe what generated them.

Gemma uses its own turn, reasoning and function-call delimiters. The
app defaults to a direct reply and the user may enable thinking. The
API's `xhigh` maps to the R4 template's `high` level. A tool call must name
an offered tool and have a complete, unambiguous argument object. The
client decides whether to execute it. The server never executes tools.

Alto (`EngineProductSlot.museGlimmer30B`) is an optional download. First
run offers Mezzo, or Pico on Macs below 16 GiB. Alto’s one file,
`Muse-Glimmer-1.5-30B-Exact-QAD-2.5bpw.gguf` (8,932,520,992 bytes), comes from
[LordNeel/Mference-Alto-30B-GGUF](https://huggingface.co/LordNeel/Mference-Alto-30B-GGUF/tree/e1acb714c8a8d504c0c7b0c8d11457086208e3d2)
at revision `e1acb714c8a8d504c0c7b0c8d11457086208e3d2`.

Alto accepts text only and always thinks. Its template takes `low`,
`medium`, `high` and `xhigh`, and an omitted effort means `xhigh`. There is
no off level, so `none` is rejected. The engine decodes its ATEM tool calls
into the same `toolCall` events as the other models, and the client decides
whether to execute them. Function names `self`, `user`, and `commentary` are
reserved for Muse's assistant message destinations and rejected on offered
tools and historical assistant calls (`EngineError.invalidRequest`); literal
`tool` remains allowed.

### Adaptive text windows in Mference

The app uses `EngineLoadOptions.standardApp` for discovery and loading.
It plans for up to 65,536 tokens including the reply. The actual window
is available as `EnginePreparedPrompt.contextLimit`. Growth checks live
RAM, memory pressure and the Metal working set. It keeps the old context
until the replacement succeeds. The next prompt must then be prefilled
again. A fixed context never grows.

If the first context cannot be admitted and the model has no usable
context, the host releases its weights before handing a retry to the
engine. A failed expansion retains a working context.

On a 32 GiB Mac the Swift-Qwen4 app profile starts at 8,192 positions
for a short request. It rounds longer first requests up to the next
multiple of 4,096 and leaves room for embedding pages read on demand.
The 65,536-token ceiling and subsequent growth checks still apply.

Gemma 4 R4 keeps keys and values in FP16. A short first text request
in the app asks for 12,288 positions on Macs with at least 32 GiB and
8,192 on smaller Macs. The extra 64 MiB of KV can fit an attachment
after a short first turn without allocating a second context. For longer
requests the engine adds 1,024 positions to the prompt and planned reply,
then rounds up in blocks of 4,096 within the cap. Under tighter memory
limits it can start smaller if the request fits. [Image requests](#images) use a
separate growth limit.

The eight global layers retain the whole context. The forty local layers
retain 1,024 positions plus a physical batch of 512, capped by the context
size. This gives **608 MiB at 8,192 tokens** and **992 MiB at 32,768 tokens**
of raw KV storage. At 32,768 positions the previous full local allocation
required 10,752 MiB. These calculations exclude the checkpoint, graph,
allocator overhead and other processes. They do not establish throughput
or hardware qualification. The engine checks the retained position range
before using a prefix. If an edit needs an evicted key, it replays from
the beginning or restores a valid encrypted prefix.

MiniCPM5 15B, Swift-Qwen4, Pico (IFM K2-Horizon 3.7B) and Muse use Q8 K and V for adaptive text on Metal.
When the preferred window is unavailable, the engine checks the actual
precision and memory cost of a smaller allocation before proceeding.
Swift-Qwen4 keeps its index in FP16. On 32 GiB Macs its adaptive path
omits the draft head and counts ten attention layers. Fixed-window
clients retain the configured draft policy. The optional rolling cache
can page older rows to encrypted temporary storage for a single text chat.
Unload, a scope change or failed generation releases the paged context.
Quantizing K and V can change answers.

Without drafting, Swift-Qwen4 can keep one recurrent checkpoint in
memory for edited text. The engine requests a 64 MiB reservation before
mapping the weights. If the first context cannot fit alongside it,
the context takes priority. A snapshot is written only at a completed
2,048-token batch boundary. An edit must share every token up to that
point, and the original attention keys and values must still be live.
Ordinary appends reuse the live prefix. Disabling prompt caching, rolling
storage, cancellation, memory pressure or a context reset prevents
reusing the saved state. This snapshot never goes to disk.

Gemma 4 R4, MiniCPM5 15B and Pico (IFM K2-Horizon 3.7B) can optionally save one encrypted text prefix
across restarts. Tokens, model, conversation, cache format and device key
must match. The live context must still fit. After a detour into another
chat, the engine can use a saved prefix when it covers at least twice as
many tokens as the current one. It checks the first chunk before clearing
the live sequence. A failure during transfer discards partial state and
replays the prompt. The app excludes private chats and requires the user
to enable document caching.

Muse keeps all 52 layers (13 global and 39 local) at the full 256-padded
context length (`swa_full`), and reuses only its live prefix. It cannot
save an encrypted prefix and does not use draft decoding. Quantized KV
also allocates per-layer F32 Hadamard rotation matrices in llama.cpp
(`52 × (128² + 64²) × 4 = 4,259,840` bytes, ~4.06 MiB), which the memory
budget charges alongside the 256-padded KV rows and 1 GiB scratch
allowance. Under the adaptive app policy (`Q8_0`), Muse plans for up to
65,536 positions (1,768 MiB of KV plus 4,259,840 bytes of rotation
matrices); on a busy 32 GiB Mac where that window cannot be admitted, it
falls back to the 32,768-position `Q8_0` baseline (884 MiB of KV plus
4,259,840 bytes, 2,004,942,848 bytes with scratch) or a smaller
4,096-aligned `Q8_0` window that fits the prompt and reply. A fixed load
defaults to 32,768 positions in FP16 (1,664 MiB of KV, no rotation
matrices, 2,688 MiB with scratch). If live memory cannot admit that
unrequested default, Muse halves it (down to 16,384 or 8,192 positions)
until it fits and reports the granted size in `EngineModelTraits.maxContext`.
An explicit `ggufMaxContext` is never halved: it is admitted whole
(charging the 256-padded allocation) or refused with
`LlamaBackendError.memoryUnavailable`.

See [context planning](../Sources/MferenceEngine/LlamaKVCapacity.swift)
and the [model-free layout and cache tests](../Tests/MferenceEngine/GemmaMemoryTests.swift).

### Check the engine from a source archive

From the extracted directory, run this with Git and Python 3.9 or later.
It needs no network, Git checkout, Apple account, GPU or model files.

```sh
python3 -B Scripts/check_engine_source.py
```

The checker reverses the [ordered patches](../Sources/LlamaCpp/vendoring/patches.txt)
in a temporary directory, compares every input with the
[upstream manifest](../Sources/LlamaCpp/vendoring/UPSTREAM.sha256), then
reapplies the patches and compares the bytes with the shipped sources.
The JSON result includes the upstream commit, patch hashes and the
`source_manifest` to compare with the packaged Metal check below. For
independent verification of the manifest, use the
[upstream checkout procedure](../Sources/LlamaCpp/vendoring/VENDORING.md).

### Metal prefill and memory checks

The app and the library server link the same `LlamaCpp` target. The
[Metal patch](../Sources/LlamaCpp/vendoring/assistant-metal.patch)
specializes operations on the GGUF blocks already present in the model.
It requires no converted checkpoint. The [paired measurement
guide](GGUF_BENCHMARKS.md) explains how to separate fresh prefill, decode,
time to first visible text and total time.

**Dense prefill.** On supported M1 through M4 GPUs, eligible projections
convert FP32 activations to FP16 once per operation. The staging path
requires contiguous inputs, compatible precision and alignment, and at
least 1,024 output rows. Most paths start at 256 tokens. For selected
Gemma projections with 33–64 tokens, one SIMD group reads packed
activations and dequantizes 16 weight rows at a time. On M1 Max, the
Q4_K gate and up projections also use this path at 17–32 tokens.
On that chip the 2,048-output attention projections at 17–64 tokens
and the FFN down projection at 17–32 tokens dequantize eight rows
at a time. Other chips retain the original 2,048-output path at
these lengths. The 8,192-output path is unchanged on all chips.
Activation staging is bounded at 32 MiB plus alignment.

For selected Gemma Q4_K and Q6_K shapes at 65–1,024 tokens, Swift-Qwen4
Q4_K and Q6_K shapes at 256–512 tokens, and MiniCPM5 Q8_0 shapes at
512–2,048 tokens, the encoder can also stage the weights
as FP16. Gemma uses independent 32-row strips below 256 tokens. A 32-row strip stores K in the order consumed by Metal SIMD
matrix multiplication. Short tails skip empty groups and compute only
the required eight-token fragments. The largest Gemma weight tile costs
112.5 MiB. Devices with a recommended working set below 20 GiB cap weight
staging at 32 MiB and those below 8 GiB skip it. Both conversions share
the lifetime of the operation's output. The allocator accounts for the
padded tail, the encoder orders every conversion before use and no
pointer crosses projections.

On M1 Max, dense IQ1_S, IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS and IQ3_S
projections with at least 2,048 inputs and outputs share each unpacked
weight tile between tokens. Above 64 tokens, four SIMD groups of 32
tokens share 32 rows. At 17–64 tokens, one SIMD group unpacks 8 rows for
all of them, or 16 from 8,192 outputs. The activations are converted and
packed once per operation, padded to a multiple of 64 tokens and bounded
at the same 32 MiB. The weights need no scratch. The order of K, the FP16
operands and the FP32 sums are those of the original kernel.

This path needs an output count divisible by 64, contiguous tensors with
16-byte aligned weights and activations, and a recommended working set of
at least 8 GiB. The rule depends on the format and shape, not the model.
Batches of up to 16 tokens, larger activations, routed experts and other
GPUs keep their original kernels.

**Attention.** Grouped queries share keys and values. On Apple GPU
family 7 the prefill path can reuse space set aside for partial decode
sums to lay out K and V for SIMD loads. The limits are 8,192 global and
2,048 local keys for Gemma, and 16,384 keys for MiniCPM5. Interleaved
FP16 and dequantized head-major MiniCPM5 data use different strides.
The dispatch checks the mask layout, dimensions, alignment, available
space and both pipelines before choosing the packed route.

**Routed experts.** The route histogram groups indices by expert.
Each result goes back to its original token and slot. Swift-Qwen4 selects
8 of 256 experts. Its IQ2_S, IQ3_XXS and IQ3_S projections stage at most
4 MiB of activations at 128–512 tokens, starting at 32 tokens on M1 Max.
Experts with few routes use 8- or 16-entry strips inside the 32-entry
tile. On M1 GPUs, eligible IQ2_S gate and up projections through 384
tokens can process those strips in two 32-column passes. Each pass
loads 64 weights along K and preserves the accumulation order. Other
tiles retain the original 64-column pass.

MiniCPM5 selects 16 of 160 experts. Its Q4_K projections use 32- and 64-entry
tiles from 512 tokens. All four formats use their original dequantizers
and FP32 accumulation order.

MiniCPM5 reductions keep the 16 products in their original FP32 order.
The larger 2,048-token physical batch at up to 32K requires
at least 32 GiB RAM and a 20 GiB recommended working set. The engine
retains the 512-token batch on smaller machines. If the wider graph
cannot be allocated for a window up to 32K, the app can retry once at
512 under the same reservation. It checks cancellation and memory
pressure first. The context length, logical batch, cache precision and
expert count stay unchanged. Above 32K the app's
MiniCPM5 Q8_0 context on eligible devices uses 1,024 tokens per batch
unless it can reserve an additional 512 MiB of RAM and Metal headroom
for 2,048. The original context reservation stays in place during the
attempt.

MiniCPM5 uses vector products for fewer than 32 fresh rows and grouped
matrix products from 32 rows. If a wider batch would absorb a final group
of 1–31 rows from the 512-token reference schedule, the engine submits
that group separately. It counts from the live or restored prefix to the
next checkpoint or end of the logical batch, using the physical width
the allocator actually granted. The [boundary test](GGUF_BENCHMARKS.md#check-minicpm5-batch-boundaries)
compares complete replies around these transitions.

Gemma retains its 512-token batch so wrapping the sliding cache preserves
the original order of attention inputs.

**Decode.** Single-token projections specialize the actual dense Gemma
Q4_K and Q6_K shapes, Swift-Qwen4's Q4_K, Q6_K and Q5_K projections,
and MiniCPM5's dense Q8_0 and routed weights. On M1 GPUs, four SIMD
groups can share the 8 KiB IQ2_S lookup table for a Swift-Qwen4 routed
gate or up projection. This requires 2,048 inputs, 512 outputs, aligned
buffers and the full eight selected experts. The loader rebuilds from
bundled sources if the default Metal library fails to load or lacks any
of its compatibility markers. The app build separately checks the full
set of required functions. A library can pass the marker check and still
be missing another function, so run both checks when replacing kernels.

On M1 Max, packed kernels multiply one token by a dense IQ1_S, IQ2_XXS,
IQ2_XS, IQ2_S, IQ3_XXS or IQ3_S matrix with at least 1,024 inputs and
2,048 outputs. The rule depends on the format and shape, not the model.
It needs contiguous tensors with FP32 activations and output, weights
aligned to 2 bytes and vectors aligned to 4. Each threadgroup stages the
codebook once, next to its partial sums, in at most 12 KiB of dynamic
threadgroup memory, plus up to 1 KiB of static threadgroup memory for the
sign lookup table (at most 13 KiB combined). This path reserves no device
memory. Products and sums keep the
order and precision of the generic kernels for activations below 2^104.
Routed experts, smaller matrices and other GPUs keep their original
kernels, as does an operation whose packed pipeline is missing or cannot
run all its SIMD groups.

The Gemma RMS and residual fusion writes both the skip row and the
next normalized row while they are live. On M1, the single-token
Swift-Qwen4 graph can combine the four-tap convolution, history update
and query and key normalization. The kernel preserves the value vector
and updated state. Unsupported layouts, overlapping live buffers and
extra graph consumers use the original operations. Metal tensor dispatch
and CPU execution retain their original paths. The shared Swift sampler handles
eligible greedy and bounded top-k requests without constructing a full
vocabulary of candidate records for each token. Sampling tests compare
fixed-seed sequences against the original chain.

Use an Apple silicon Mac with macOS 26 or later, full Xcode and Swift 6.2
or later. SwiftPM needs access to the pinned packages on first use.
Run these checks from the repository root with no model test gates set.
They require no model download or personal data.

```sh
Scripts/test.sh -j 4 --filter 'LlamaCppTests|LlamaSelectionTests|GemmaMemoryTests|LlamaKVCapacityTests|EngineColdAdmissionTests'
python3 -B -m unittest discover -s Scripts/tests -p 'test_simulate_mac_memory.py' -v
python3 -B Scripts/simulate_mac_memory.py --output scratch/three-model-release/simulation
```

On a supported Metal device, [PrefillTileTests](../Tests/LlamaCpp/PrefillTileTests.swift)
compares wide projections against unstaged slices on identical quantized
blocks. It covers shared inputs, a second graph execution with new data,
partial tiles, offset views and allocation limits.
[IQPrefillTests](../Tests/LlamaCpp/IQPrefillTests.swift) covers the dense
IQ projections. Its control reads the same activations through padded
rows, which keep the original kernel. It also compares single weights
with the CPU decoder. The [attention
tests](../Tests/LlamaCpp/GemmaAttentionTests.swift) compare grouped paths
with generic attention. See [vendoring](../Sources/LlamaCpp/vendoring/VENDORING.md)
to reproduce the local patches against the upstream pin.

[IQDecodeTests](../Tests/LlamaCpp/IQDecodeTests.swift) compiles the
single-token IQ kernels from the checkout. It compares the packed and
generic kernels bit for bit, and both with a scalar CPU model, over every
codebook index, sign pattern and block scale. It then runs complete
projections through the engine's own dispatch.

[SwiftQwenProjectionTests](../Tests/LlamaCpp/SwiftQwenProjectionTests.swift)
compares synthetic IQ2_S expert projections with reference columns during
single-token and batched execution. It also checks CPU gathers of 16
IQ4_NL table rows. These operator checks cannot establish the performance
or accuracy of an entire checkpoint.

After the filtered tests, verify packaged Metal on a physical Apple GPU.
Install Apple's Metal Toolchain component for the active Xcode.
`MFERENCE_METAL_TOOLS` should name the directory containing both
`metal` and `metallib`. The example discovers it through Xcode and
stages a new release server directory without launching the server.

```bash
metal=$(xcrun --sdk macosx --find metal)
export MFERENCE_METAL_TOOLS="$(dirname "$metal")"
test -x "$MFERENCE_METAL_TOOLS/metal" && test -x "$MFERENCE_METAL_TOOLS/metallib"
swift build -j 4 -c release --force-resolved-versions --product MferenceServer
python3 -B Scripts/stage_gguf.py --metal-tools "$MFERENCE_METAL_TOOLS" \
  --out scratch/contributor-metal
python3 -B Scripts/verify_precompiled_metal.py \
  scratch/contributor-metal/Mference_LlamaCpp.bundle/Contents/Resources \
  scratch/metal-equivalence
```

To test the packaged app instead, pass its
`Contents/Resources/Mference_LlamaCpp.bundle/Contents/Resources` directory
as the first argument. The app bundle must contain `default.metallib` and
`ggml-tensor.metallib`. With `MFERENCE_METAL_TOOLS` unset, `bundle.sh`
keeps only the shader sources.

The script copies the built test fixture to a temporary directory and
checks three launches. The first compiles from source. The second must
load the packaged binary without compiling kernel sources. The third
truncates only the temporary copy of the default library and verifies
that the loader recovers using source. `parity.json` records the two input
library hashes, tensor API status and digests of the synthetic outputs.
Add `--previous-library /path/to/beta.1/default.metallib` for a fourth
test. A previously valid library can load with incompatible kernels.
The loader checks for the ordered expert reduction and recurrent
preparation kernels and recompiles from source if either is missing. The test requires identical bytes in every
run. Only a tensor-capable GPU exercises the separate tensor library.
Only M1 Max dispatches the dense IQ kernels. Other GPUs log the same
fixtures from the generic kernels, so a run there does not qualify them.

### Memory simulation and live admission

The [simulator](../Scripts/simulate_mac_memory.py) checks file sizes and digests from
[`ProductWeights.swift`](../Sources/MferenceEngine/ProductWeights.swift)
against the audited pins. Its Swift-Qwen4 estimates use the original
IQ4_NL companion, including the 16 independently indexed head ranges.
The table page estimates below apply only to that version.
The script writes `inputs.json`, `scenarios.csv`,
`routing.csv` and `summary.md`. The grid covers 8, 16, 24 and 32 GiB,
three pressure levels, three assumed SSD rates and seven prompt/reply sizes
for each of the three checkpoints. The 756 text scenarios leave the larger
of 4 GiB or a quarter of RAM free for macOS and other apps.

For a 3,584-token prompt and a 512-token reply, the simulator gives these
estimates. They include the weights, KV and graph allowance. They exclude
the image encoder and Swift's on-demand table pages.

| Model | Minimum at 4K | First window requested | First window estimate |
| --- | ---: | ---: | ---: |
| Gemma 4 R4 on 16 and 24 GiB Macs | 8.91 GiB | 8,192 | 8.97 GiB |
| Gemma 4 R4 on a 32 GiB Mac | 8.91 GiB | 12,288 | 9.03 GiB |
| MiniCPM5 15B | 10.66 GiB | 65,536 | 11.53 GiB |
| Swift-Qwen4 on a 32 GiB Mac | 15.62 GiB | 8,192 | 15.68 GiB |

**On 8 GiB Macs, only Pico (IFM K2-Horizon 3.7B) is supported.** Gemma alone needs 7.41 GiB for weights
and 4K KV before the 1.5 GiB graph allowance. With 4 GiB available to
the engine, the dense-matrix lower bound is 5.25 GB of SSD reads per
serial decode step. Even allowing 6 GiB for the engine leaves 3.10 GB
per step. Both sparse models use synthetic expert choices. Swift-Qwen4's
40 target layers select 358.1 MB of expert weights per step. Even with
ideal reuse it needs at least 561.0 MB of main-shard reads per serial
step under the 4 GiB budget, before embedding pages. Uniform independent
requests would touch about 0.96 GiB of table pages at 4K and 5.65 GiB
at 32K. Repeated rows and real prompts can change those figures.
The SSD figures omit computation and contention. They cannot establish
speed, accuracy or hardware qualification.

The [live memory budget](../Sources/Mference/Runtime/Configuration/LiveMemoryBudget.swift)
also checks available RAM, pending allocations, system pressure and a
512 MiB Metal margin. Normal pressure alone cannot guarantee a load.
On a 16 GiB Mac an initial 8K Gemma context needs 1,632 MiB for KV and
scratch after mapping weights, plus a 512 MiB margin. On Macs with at least
32 GiB, a cold mapped load can count a bounded share of file-backed pages.

For a resize, the engine first tries its normal live budget. macOS can
report no provably inactive file pages even under normal pressure. If
that check declines, the app's pinned FP16 R4 model on a Mac with at
least 32 GiB can request the smallest sufficient 4K-aligned replacement,
up to the compact 32K baseline of 2,016 MiB including scratch.

- The physical plan charges the mapped weights, image encoder, old KV
  and graph allowance, and the full new KV and scratch at the same time.
- File-backed pages count at most up to the checkpoint size. Free bytes
  plus this pool must cover the request and the larger of 4 GiB or one
  eighth of RAM. The same amount must fit outside wired and compressed
  memory. Free bytes plus half the pool must independently cover the
  replacement and 512 MiB. This assumes some file pages are reclaimable.
  The counters cannot identify individual model pages.
- The engine checks pressure again, debits pending allocations and
  requires Metal room for the full replacement plus 512 MiB. The original
  context stays live until the replacement succeeds.

### Model descriptors

The engine name (`EngineKind`, always `llama.cpp`) is metadata. The UI shows
it only in the model picker, and the API carries it as a plain field.

An `EngineModelDescriptor` is everything known before loading: ID, display
name, engine, format (GGUF header facts), location, size
on disk, native context, and product slot. `EngineCatalog` is a sorted,
duplicate-free set of descriptors, plus the models it found but declined
(`EngineCatalogSkip`, with a reason). A request for a declined model fails
with that reason instead of "unknown model".

## Requests

A request is the runtime's own chat types (`MFTokenizer.Message`,
`MFTokenizer.FunctionDefinition`, `GenerationConfig`, `QwenReasoningEffort`)
wrapped in `EngineRequest`, so the server's validated request maps onto it
field by field. A loaded model handles it in two steps:

1. `prepare(_:)` renders the prompt with the model's chat template and checks
   it against the context. Anything that can reject a request happens here,
   as `EngineError.invalidRequest` with the server's error codes. Nothing has
   been streamed yet, so a client can still answer with a 400.
2. `generate(_:onEvent:)` streams `EngineEvent`s (`content`, `reasoning`,
   `toolCall`) in order and returns an `EngineCompletion`: the same text and
   calls, the finish reason (`stop`, `length`, `tool_calls`), usage, and
   timings. Cancelling the calling task stops generation at the next token
   with `CancellationError`, and the model stays usable.

`EngineModelTraits` says what the loaded model supports: chat dialect,
sampling defaults, effective context, reasoning-effort support, prefix reuse,
whether draft (MTP) decoding is active, and whether it accepts images. The dialect comes from the loaded
tokenizer, which is why a request is validated after its model is resident.

### Images

`EngineRequest.media` maps the index of a user message to its images, as
`EngineMedia` values: packed 8-bit RGB with a SHA-256 of the size and pixels.
`EngineMedia.image(encoded:)` decodes any format ImageIO reads, applies its
orientation, and caps the longest side at 4,096 px; the vendored llama.cpp
carries no image decoders.

- Only a model whose `traits.supportsVision` is true accepts images: a GGUF
  model that discovery paired with a vision projector (see
  [Discovery](#discovery)). Every other model, and an image on a message that
  is not a user message, fails in `prepare` with `unsupported_content`.
- The prompt is what llama.cpp's server builds at the pin: a message with
  images reaches the chat template as one string, a media marker per image
  and then the text. `mtmd_tokenize` inserts the delimiters and image tokens
  for the checkpoint's vision architecture. The marker is random per load.
- Prefill follows llama.cpp's `mtmd-helper`: text at one position per token,
  and each image encoded by the projector and decoded as embeddings at its
  model-specific positions. The image consumes the chunk's reported `n_pos`.
  In `EnginePreparedPrompt.promptTokens` each vision token is
  `EngineMedia.placeholderToken` (-1), so the count is the context the prompt
  fills. Image requests use ordinary decoding without MTP.
- Gemma sets the projector's image token limit to the physical batch size,
  512 tokens. Each noncausal image chunk must fit in one batch. The first
  projector load rechecks pressure and the remaining Metal working set.
- In the adaptive app a first image request asks for 32,768 positions and
  can start at 8,192. For a later image in a compact session the engine counts
  the tokenized text and image placeholders, adds the requested reply and
  rounds up to a 4,096-position boundary. Growth for this request stops at
  32,768 positions. A larger existing text window stays available. If the
  replacement cannot fit alongside the original, the engine keeps the
  original window and checks whether it can serve the request.
- Prefix reuse checks each image's full SHA-256 and the retained attention
  range. A changed image stops reuse at its start. Missing local keys force
  a fresh prefill.
- The projector loads on the first request with an image. A Gemma image
  resize keeps the projector and binds a fresh batch to the new KV cache.
  A text resize releases it until another image arrives. A text-only
  session never holds the projector.

## The host

`EngineHost` is an actor that owns the single model slot.

- **One model at a time.** A request for another model
  first releases the resident one: the host calls its `unload()`, waits for
  it, and drops its reference. Only then does it start the next load, so peak
  memory is one model. The release finishes before the load starts, and the
  observer events show it in that order.
- **One request at a time, first come first served.** Requests, explicit
  loads and unloads, and idle unloads all pass through one FIFO gate, so a
  swap never happens under a running request. `withModel(_:onQueued:_:)` holds the gate
  for its whole body. A client validates against `traits`, prepares, commits
  its response, and generates inside one body. `generate(modelID:...)` and
  `stream(modelID:request:)` are built on it. `maxQueuedRequests` bounds the
  line, and one request more gets `EngineError.queueFull`.
- **Cancellation.** Cancelling the calling task, or `cancelActiveRequest()`,
  stops the running request at the next token. A request cancelled while its
  model loads stops before its body runs. The load itself is never
  interrupted: the old model is already released, and abandoning the new one
  halfway would leave the host empty for nothing. A cancelled waiter leaves
  the line without running. A `stream` request belongs to its iterator: it
  starts when iteration starts and is cancelled when iteration ends early,
  even if the caller keeps the sequence. A stream ends with `.completed` or
  throws; cancelling the iterating task makes it throw `CancellationError`.
- **Load failure** leaves the host empty, with the failure in
  `status.lastLoadFailure`, and rethrows the backend's own error. The previous
  model was already released before the failed load started.
- **Idle unload.** With `idleUnloadAfter` set, the resident model is released
  once nothing has used it for that long. Any request or load re-arms the
  timer, and nothing is armed while the host is empty.
- **Shutdown** fails waiting requests with `EngineError.shuttingDown`, cancels
  the running one, releases the model, and refuses new work. It completes
  even if its caller is cancelled, and a second call waits for the first.

### Status and events

`host.status` can be read synchronously from any thread, such as a NIO
channel callback or a SwiftUI view, while a load runs. It holds:

| Phase | Meaning | `health` |
| --- | --- | --- |
| `empty` | nothing resident | `ok`, no model |
| `loading` | loading, or swapping in, `targetModelID` | `loading`, target |
| `ready` | `residentModelID` is usable | `ok`, resident |
| `unloading` | releasing `targetModelID` (idle, requested, shutdown) | `ok`, no model |

It also counts active and queued requests (a request is active from the moment
it holds the model slot, including a load it triggers), keeps the last load
failure, and says whether shutdown has begun.
`health` is the server's existing `/health` shape.

The `observer` receives `EngineHostEvent`s in order. A swap from A to B is
`unloadStarted(A, .swap(to: B))`, `unloadFinished(A)`,
`loadStarted(B, replacing: A)`, then `loadFinished(B, seconds)` or
`loadFailed(B, message)`. A client logs these lines (the server keeps its
`swap started`, `swap finished` and `swap failed` lines this way), and memory
validation checks them for release before load.

## Backends

An `EngineBackend` loads models of one `EngineKind`. The host keeps one
backend per kind and calls `load` only with no other model resident.
`EngineLoadOptions` carries one set of options for every backend:

- `ggufMaxContext` sets a fixed GGUF context and disables adaptive growth.
  When `ggufMaxContext` is nil, a fixed load defaults to the smaller of
  32,768 tokens and the native maximum (with FP16 KV by default); for Muse,
  that unrequested default may halve down to 8,192 tokens under memory
  pressure, and `traits.maxContext` reports the window actually allocated.
  An explicit `ggufMaxContext` (including the server's numeric
  `--max-context`) is admitted whole or refused, never lowered. Padding to
  256 positions inside llama.cpp is charged to the memory budget and never
  increases the caller's usable token count.
- `growTextContext` defaults to false in the engine. When enabled on a
  supported layout, `traits.maxContext` is the planning ceiling.
  `kvCacheType` defaults to FP16 in the library.
- `EngineModelDescriptor.resolvedContext(options:)` gives the pre-load
  `max_model_len` value for `/v1/models` from the descriptor and load
  options alone, so it does not reflect runtime halving of Muse's default
  fixed window or adaptive growth above 32,768. Adaptive clients should
  read `EnginePreparedPrompt.contextLimit` after preparing each request.
- `draftDecoding` can permit MTP when the file contains a supported draft
  head and the memory plan allows it. `.off` disables it. `traits.usesDraftDecoding`
  reports which, and `EngineTimings` carries drafted and accepted tokens.
- `promptCacheMode` and `promptCacheBytes` are the prompt-cache controls in
  [RUNTIME_CONTROLS.md](RUNTIME_CONTROLS.md).

A backend ignores the options that do not apply to it.

`FakeEngineBackend` is a scripted backend shipped in the library for tests of
the engine and of its clients. It loads nothing. A model is a list of events,
with latches to hold a load or a generation at a known point. Its journal
records load, unload, deinit, and generation order, and counts the most
models live and the most generations running at once.

## Embeddings

`LlamaEmbedder` turns text into vectors with a pooled GGUF embedding model
through the same vendored llama.cpp. The Mac app's Find uses it with the text
part of EmbeddingGemma 2 (`gemma-embedding2`, Q8_0, about 310 MB) and, when
photos, video and audio are on, its image and audio encoders (the `mmproj`
GGUF, Q8_0, about 555 MB), which map pictures and sound into the same space
as text.

- It is not an `EngineModel` and the host never sees it: it is a second,
  small llama.cpp model and context beside the one resident model, so a search
  never evicts the model a chat is using.
- The weights are mapped (`use_mmap`) and offloaded to Metal like a GGUF chat
  model (`MFERENCE_LLAMA_GPU_LAYERS` applies). The context has embeddings on,
  the model's own pooling, and no KV cache (non-causal attention).
- `embed(_:)` tokenizes each text with the model's special tokens, cuts it to
  `maxSequenceTokens` (2,048), packs up to `maxSequences` (16) texts into one
  batch as separate sequences, and returns one pooled vector per text, as the
  model writes it (callers truncate and normalise). Calls are synchronous and
  serialised; `unload()` frees everything.
- With `mediaModelPath`, `embed(media:)` takes an image (packed RGB, already
  at `imageSize(width:height:tokens:)`: the budget filled in 48-px tiles, as
  the reference processor sizes it) or up to 30 s of 16 kHz mono audio.
  llama.cpp's multimodal library (`mtmd`, vendored without its decoders; the
  caller decodes) encodes it, and the rows go through the text model framed
  as `<bos> <|image> rows <image|> <eos>` (or the audio markers) in one mixed
  `llama_batch_ext`. The media encoder loads on the first media call.
  `embed(media: [LlamaMediaInput])` embeds many at once: same-size images
  share one vision-encoder pass (`mtmd_batch_encode`, up to 1,024 tokens),
  and up to 16 encoded inputs share one text-model pass, with the same
  vectors as one at a time; an input that fails is nil.
- `LlamaEmbedderTests` covers batch packing and image sizing without a model;
  its real-model cases run only with `MFERENCE_EMBEDDING_GGUF` (and
  `MFERENCE_EMBEDDING_MMPROJ` for media) set, under the machine lock.

## Discovery

`EngineCatalogDiscovery.discover` builds the catalog from what is on disk.
Discovery reads file sizes and GGUF headers. It does not run inference. The
Mac app separately verifies the product digests.

- **Library roots**, in order: the `Mference.libraryRoot` default (or
  `MFERENCE_LIBRARY_ROOT`), `~/llm-models`, the package checkout's
  `scratch/`, and `~/Library/Application Support/Mference`.
- **GGUF files** are the `.gguf` files directly in each root and in
  `~/llm-models/gguf` (a symlinked file counts). `EngineGGUFReader` parses
  only the header, through a 1 MiB read window: the
  architecture, `general.name`, `<arch>.context_length`, the tensor count,
  and the `blk.N.nextn.*` tensors of an MTP head. Swift-Qwen4 is listed
  once under its main file, with the combined size of the selected pair.
  Other split GGUFs are skipped.
- **Vision projectors** attach to a descriptor via
  `EngineModelDescriptor.visionProjector`. The product catalog pairs
  only the matching R4 encoder. A missing or incompatible encoder leaves
  text generation available. An encoder never gets a model ID of its own.

### Product allowlist

Discovery matches exact product filenames, checks
the physical memory floor, verifies the architecture and part sizes and
requires a context length in the GGUF header. The two Swift-Qwen4 files
must be in the same directory. A missing shard, a different quantization
or a renamed checkpoint with incompatible metadata is skipped.
The server reports why a requested but skipped model cannot run.

Swift-Qwen4 uses the same IQ2_S main file with either of two
[pinned tables](../OPEN_SOURCE_LICENSES.md). New installs use
`Qwen4-35B-A3B-PLE-Q1_0.gguf` (2.88 GB). The engine supplies both paths
to llama.cpp and requests on-demand reads even though this table is
below the automatic 4 GiB threshold. An original IQ4_NL second shard
takes precedence when present. If that file is damaged, verification
fails even with a valid compact table beside it, because llama.cpp
still probes the numbered shard. Both pairs require 32 GiB.
