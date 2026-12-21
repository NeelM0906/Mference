# MferenceEngine

`MferenceEngine` is the library between the runtime and its clients. It lists
the models the product offers, keeps exactly one of them loaded, and runs
chat requests on it, whatever runs the model underneath: Mference's own
runtime for `.gturbo` installs, or llama.cpp linked in-process for `.gguf`
files. Both the SwiftUI app and the library server use this API.

```
MferenceServer (OpenAI API)   ·   SwiftUI app
        │                          │
        └────────── MferenceEngine ┘
   EngineCatalog   which models exist, by stable ID
   EngineHost      one resident model, one request at a time
   EngineModel     prepare (render) → generate (stream) → completion
     ├─ NativeBackend   Model + ForwardRunnerFactory + runRawCompletion
     └─ LlamaBackend    libllama (the three Mac app checkpoints)
```

This page covers the public API, the identifiers, and the lifecycle. Server
behaviour is in [OPENAI_SERVER.md](OPENAI_SERVER.md).

## Models and identifiers

The Mac app and `MferenceServer --library` share
[`EngineProductSlot.shipping`](../Sources/MferenceEngine/EngineTypes.swift).
Only these checkpoints are product models. Each uses the in-process GGUF
backend and the chat template stored in its main file.

| Public ID | Architecture | Files | Memory floor |
| --- | --- | --- | --- |
| `gemma4-12b-mference-v2-r4-q4_k_m` | `gemma4` | Q4_K_M plus the matching F16 image encoder | 16 GiB |
| `minicpm5-15b-a2.5b-q4_k_m` | `minicpm5_moe` | Q4_K_M | 16 GiB |
| `swift-qwen4-35b-a3b-iq2_s` | `qwen4exp` | IQ2_S weights and the companion table | 32 GiB |

[ProductWeights.swift](../Sources/MferenceEngine/ProductWeights.swift) pins
the exact names, byte counts and SHA-256 digests. The installer includes
the first model and encoder. For the second and third, the app downloads
only after approval. The decoder retains historical IDs so earlier
transcripts can still describe what generated them.

Gemma uses its own turn, reasoning and function-call delimiters. The
app defaults to a direct reply and the user may enable thinking. The
API's `xhigh` maps to the R4 template's `high` level. A tool call must name
an offered tool and have a complete, unambiguous argument object. The
client decides whether to execute it. The server never executes tools.

### Adaptive text windows in Mference

The app uses `EngineLoadOptions.standardApp` for discovery and loading.
It plans for up to 65,536 tokens including the reply. The actual window
is available as `EnginePreparedPrompt.contextLimit`. Growth checks live
RAM, memory pressure and the Metal working set. It keeps the old context
until the replacement succeeds. The next prompt must then be prefilled
again. A fixed context never grows.

Gemma 4 R4 keeps keys and values in FP16. The first text request usually
starts with 8,192 positions. For longer requests the engine adds 1,024
positions to the prompt and planned reply, then rounds up in blocks of
4,096 within the cap. This can keep the next turn in the same context
for at most 64 MiB of extra KV. Under tighter memory limits it can
start smaller if the request fits. [Image requests](#images) use a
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

MiniCPM5 15B and Swift-Qwen4 use Q8 K and V for adaptive text on Metal.
When the preferred window is unavailable, the engine checks the actual
precision and memory cost of a smaller allocation before proceeding.
Swift-Qwen4 keeps its index in FP16. On 32 GiB Macs its adaptive path
omits the draft head and counts ten attention layers. Fixed-window
clients retain the configured draft policy. The optional rolling cache
can page older rows to encrypted temporary storage for a single text chat.
Unload, a scope change or failed generation releases the paged context.
Quantizing K and V can change answers.

Gemma 4 R4 and MiniCPM5 15B can optionally save one encrypted text prefix
across restarts. Tokens, model, conversation, cache format and device key
must match. The live context must still fit. See [context planning](../Sources/MferenceEngine/LlamaKVCapacity.swift)
and the [model-free layout and cache tests](../Tests/MferenceEngine/GemmaMemoryTests.swift).

### Metal prefill and memory checks

The app and the library server link the same `LlamaCpp` target. On M1
through M4, an eligible matrix multiplication converts a block of FP32
activations to FP16 once before processing the output rows. The old
simdgroup kernel performed this conversion in every output tile.
Weights, accumulator precision and the token order stay the same.

This path requires a two-dimensional Q4_K, Q5_K or Q6_K weight matrix,
at least 1,024 output rows, a contiguous FP32 input of at least 256 tokens,
and compatible alignment and precision. Conversion uses at most 32 MiB
plus alignment in the operation's own Metal allocation. At the default
512-token batch size the R4 feed-forward projections have 3,840 or 15,360
input values per token. Their temporary space is 3.75 or 15 MiB respectively.
The encoder orders each conversion before the multiplication, then the graph
allocator can reuse the space. No pointer is retained for another projection.
Decode, short batches, CPU, M5 and the tensor API retain their existing paths.

With no model test gates set, run these checks from the repository root.
They require no model download or personal data.

```sh
Scripts/test.sh -j 4 --filter 'PrefillTileTests|SparseScratchTests|SwiftQwenProjectionTests|LlamaCppSmokeTests|GemmaMemoryTests|LlamaKVCapacityTests'
python3 -B -m unittest discover -s Scripts/tests -p 'test_simulate_mac_memory.py' -v
python3 -B Scripts/simulate_mac_memory.py --output scratch/three-model-release/simulation
```

On a supported Metal device, [PrefillTileTests](../Tests/LlamaCpp/PrefillTileTests.swift)
compares wide projections against unstaged slices on identical quantized
blocks. It covers shared inputs, a second graph execution with new data,
partial tiles and allocation limits. Check both 32- and 64-token tiles on
M1 Max. [Vendoring instructions](../Sources/LlamaCpp/vendoring/VENDORING.md)
describe how to reproduce the local patches against the upstream pin.

[SwiftQwenProjectionTests](../Tests/LlamaCpp/SwiftQwenProjectionTests.swift)
compares synthetic IQ2_S expert projections with reference columns during
single-token and batched execution. It also checks CPU gathers of 16
IQ4_NL table rows. These operator checks cannot establish the performance
or accuracy of an entire checkpoint.

After the filtered package tests above, verify the packaged Metal resources
on a Mac with a physical Apple GPU. Point the script at the directory
containing `default.metallib` and `ggml-tensor.metallib` inside the app.

```bash
python3 -B Scripts/verify_precompiled_metal.py \
  "/path/to/Mference.app/Contents/Resources/Mference_LlamaCpp.bundle/Contents/Resources" \
  scratch/metal-equivalence
```

The script copies the built test fixture to a temporary directory and
checks three launches. The first compiles from source. The second must
load the packaged binary without compiling kernel sources. The third
truncates only the temporary copy of the default library and verifies
that the loader recovers using source. `parity.json` records the two input
library hashes, tensor API status and digests of the synthetic outputs.
The test requires identical bytes in all three runs. Only a tensor-capable
GPU exercises the separate tensor library.

### Memory simulation and live admission

The [simulator](../Scripts/simulate_mac_memory.py) checks file sizes and digests from
[`ProductWeights.swift`](../Sources/MferenceEngine/ProductWeights.swift)
against the audited pins. The main Swift-Qwen4 shard has no archived
tensor directory, so its active expert traffic remains unknown.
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
| Gemma 4 R4 | 8.91 GiB | 8,192 | 8.97 GiB |
| MiniCPM5 15B | 10.66 GiB | 65,536 | 11.53 GiB |
| Swift-Qwen4 | 15.62 GiB | 65,536 | 16.28 GiB |

**8 GiB remains unsupported.** Gemma alone needs 7.41 GiB for weights
and 4K KV before the 1.5 GiB graph allowance. With 4 GiB available to
the engine, the dense-matrix lower bound is 5.25 GB of SSD reads per
serial decode step. Even allowing 6 GiB for the engine leaves 3.10 GB
per step. MiniCPM5 routing scenarios use synthetic expert choices.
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

The engine name (`mference` or `llama.cpp`, `EngineKind`) is metadata. The UI
shows it only in the model picker, and the API carries it as a plain field.

An `EngineModelDescriptor` is everything known before loading: ID, display
name, engine, format (a `.gturbo` family or GGUF header facts), location, size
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

- **One model at a time across all backends.** A request for another model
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

- `nativeMaxContext`: the context of `.gturbo` models. It defaults to the
  server's `--max-context` default of 16,384, and nil means each model's
  native maximum (`--max-context max`). A descriptor's `hostContextCap`
  lowers either: Inkling 2 Mini runs at most 16,384 tokens (the tested
  maximum on 32 GB) on a Mac under 48 GB, where its expert residency plan
  stages layers.
- `ggufMaxContext` sets a fixed GGUF context and disables adaptive growth.
  A fixed window defaults to 32,768 tokens and respects the native maximum.
  The server's numeric `--max-context` can lower that default. Padding
  inside llama.cpp never increases the caller's usable token count.
- `growTextContext` defaults to false in the engine. When enabled on a
  supported layout, `traits.maxContext` is the planning ceiling.
  `kvCacheType` defaults to FP16 in the library.
- `EngineModelDescriptor.resolvedContext(options:)` gives the value before
  loading for `/v1/models`. Adaptive clients should read
  `EnginePreparedPrompt.contextLimit` after preparing each request.
- `draftDecoding` can permit MTP when the file contains a supported draft
  head and the memory plan allows it. `.off` disables it. `traits.usesDraftDecoding`
  reports which, and `EngineTimings` carries drafted and accepted tokens.
- The native runtime controls already documented in
  [RUNTIME_CONTROLS.md](RUNTIME_CONTROLS.md): prompt-cache mode and bytes,
  integrity policy, shadow-prefetch budget, prefill chunk, reserved KV.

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
Discovery reads metadata, file sizes, manifests, receipts and GGUF
headers. It does not run inference. The Mac app separately verifies
product digests and excludes non-product checkpoints.

- **Library roots**, in order: the `Mference.libraryRoot` default (or
  `MFERENCE_LIBRARY_ROOT`), `~/llm-models`, the package checkout's
  `scratch/`, and `~/Library/Application Support/Mference`. These are the
  roots `MferenceServer --library` has always scanned. Each root
  contributes itself and its immediate subdirectories as `.gturbo`
  candidates.
- **`.gturbo` installs** pass `EngineInstallProbe`: a manifest whose
  architecture matches its family's baseline, `packed_experts/layout.json`,
  and an install receipt bound to the manifest. These are the same checks as
  the server's probe. A partial install, or a family with no runner, is
  reported as skipped with the reason.
- **GGUF files** are the `.gguf` files directly in each root and in
  `~/llm-models/gguf` (a symlinked file counts). `EngineGGUFReader` parses
  only the header, through a 1 MiB read window: the
  architecture, `general.name`, `<arch>.context_length`, the tensor count,
  and the `blk.N.nextn.*` tensors of an MTP head. A split GGUF
  (`-00001-of-0000N`) is served only as a product file, from its first part,
  when every other part is in the same directory (llama.cpp opens them by
  name), and its size is the parts' sum; its later parts are not listed.
  Other split GGUFs are skipped.
- **Vision projectors** attach to a descriptor via
  `EngineModelDescriptor.visionProjector`. The product catalog pairs
  only the matching R4 encoder. A missing or incompatible encoder leaves
  text generation available. An encoder never gets a model ID of its own.

### Product allowlist

`EngineCatalogScope.product` matches exact product filenames, checks
the physical memory floor, verifies the architecture and part sizes and
requires a context length in the GGUF header. The two Swift-Qwen4 files
must be in the same directory. A missing shard, a different quantization
or a renamed checkpoint with incompatible metadata is skipped.
The server reports why a requested but skipped model cannot run.

The developer scope `.all` (the server's `--catalog all`) also lists every
other runnable model. Native installs keep the server's identifier rules:
the family ID, or `<id>@<directory basename>` when the ID is shared or
already taken by a product model, then `#n`. A GGUF that is not a product
file is listed as its lowercased file name without `.gguf`.

## Native backend

`NativeBackend` runs `.gturbo` installs. Its model, `NativeEngineModel`, is
the server's `ServerModelSession` lifted unchanged:

- load: `Model.load`, then `ForwardRunnerFactory.make`
- render with the install's tokenizer
- single- or multi-prefix prompt reuse
- structured decoding and stop strings
- the shared `runRawCompletion` loop

It is an adapter, so its output is byte-identical to the server's. `unload()` drops the model, runner, KV, and prompt caches, so the
memory is released before the host loads the next model. The backend's
operator notices (`--verify` fallback, prompt-cache sheds) reach the
`onNotice` callback for the server's log.
