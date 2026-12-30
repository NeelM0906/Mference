# Vendored llama.cpp

`Sources/LlamaCpp` builds a subset of [llama.cpp](https://github.com/ggml-org/llama.cpp)
in-process for the GGUF models of `MferenceEngine`, with the Metal backend for
full GPU offload. Nothing in this directory (`vendoring/`) is compiled.

## Pin

| | |
|---|---|
| Upstream | `ggml-org/llama.cpp` |
| Commit | `74e7f44650e264c311e777cd894e24f9847dc050` (2026-12-03, "model: qwen4 (#33626)") |
| Why this commit | The model loader maps `qwen4exp` to `LLM_ARCH_QWEN4EXP`. Its tokenizer maps `tokenizer.ggml.pre = qwen4` to the Qwen3.5 pre-tokenizer with `ignore_merges`. The previous pin rejects it. This pin also supports optional nextn (MTP) tensors and the `draft-mtp` decoder. |

Moving the pin needs a recorded reason in the table below and a fresh G6
token-identity run for every GGUF product model.

| Date | From → to | Reason |
|---|---|---|
| 2026-11-18 | — → `b1b770d9` | initial vendoring |
| 2026-12-03 | `b1b770d9` → `74e7f446` | Qwen4-35B-A3B GGUFs (`qwen4` pre-tokenizer, ggml-org/llama.cpp#33626); 610 upstream commits |

## What is here

[`UPSTREAM.sha256`](UPSTREAM.sha256) records the unmodified inputs at the pin.
The third column is the upstream path. Paths are kept,
except that public headers from `include/` and `ggml/include/` are gathered
into `include/`, SwiftPM's public-headers directory. Three files are generated
from upstream's own `*.in` templates (version `1.0.0`, commit `74e7f446`,
build 0) and are marked `generated` in the manifest.

The multimodal library (`tools/mtmd`, its public `mtmd.h` gathered into
`include/`) is vendored without its helpers (`mtmd-helper*`): its callers
decode images and audio themselves (Find uses Apple's frameworks) and hand
over pixels and samples, so the helpers' decoders (stb_image, miniaudio,
ffmpeg) are not needed. Every model graph upstream's `mtmd` target builds is
included, because `mtmd.cpp` references them all. `mtmd-audio.cpp` declares a
`constexpr bool DEBUG`, which collides with the `DEBUG=1` SwiftPM defines in
debug builds, so the target's C++ flags add `-UDEBUG`.

## Local changes

Mference also owns these files.

- `include/module.modulemap`: exports the C headers to Swift as `LlamaCpp`.
- `include/mference_mtp.h`, `shim/mference_mtp.cpp`: a C API over llama.cpp's
  own `common_speculative` (`draft-mtp`) for MTP speculative decoding, whose
  step follows upstream's `examples/speculative-simple` at the pin.
- `vendoring/`: this note, `vendor.sh`, the manifest, and copies of the
  llama.cpp (MIT, identical to the repository's `LICENSE-GGML`) and
  nlohmann/json (MIT) licences.

The Metal kernel sources (`ggml/src/ggml-metal/kernels`) and two headers
(`ggml-metal-impl.h`, `ggml-common.h`) are SwiftPM resources.
[The app build](../../../App/Scripts/compile_metal.py) can add
`default.metallib` and `ggml-tensor.metallib` to that same bundle before
signing. The loader resolves the bundle through `SWIFTPM_MODULE_BUNDLE`.
Preserve the source files for runtime compilation if the default library
is absent or Metal cannot load it.

The design decisions (vendoring rather than a prebuilt framework, Metal kernels
as a resource, compile settings, CI cost) are recorded in the engine program's
T2 build note.

The vendor script also applies these patches to the pinned upstream tree.

- [qsa-index.patch](qsa-index.patch) keeps Qwen 4 indexer scatter and gather
  rows FP16 when the main attention cache uses Q8 or Q4.
- [rolling-qsa.patch](rolling-qsa.patch) is applied after the index patch.
  For the pinned Qwen 4 single-sequence text path it keeps a short raw
  ring and one FP16 index key per complete group of four. Optional paging
  invokes the local `shim/mference_pager.h` CPU operation after sparse
  selection, before cache writes. The output mask addresses the physical
  K/V rows. Check both target and MTP draft on any upstream graph change.
- [prefix-stream.patch](prefix-stream.patch) grants a narrow friend to the
  sequence I/O adapter. The local shim streams at most 1 MiB at a time
  and catches exceptions at the C boundary. Revisit the file binding
  version on any change to the upstream state layout.
- [prefill.patch](prefill.patch) adapts Mference's earlier Metal work
  between `35a33464` and `9f6a8142` to this pin. The M1 Max dispatches
  four independent scalar-gate rows per SIMD group without replay, widens
  eligible quantized matrix tiles to 64 tokens and groups expert work by
  token tile. Keep grid dimensions, function constants, shared memory and
  pipeline keys in sync. Other devices retain their existing dispatch.
- [prefill-staging.patch](prefill-staging.patch) applies after the tile
  patch. On M1 through M4, large contiguous Q4_K, Q5_K and Q6_K matrix
  projections stage the existing conversion of FP32 activations to FP16
  once per operation. The Metal buffer planner accounts for the temporary
  space (at most 32 MiB plus alignment) in the output allocation. The
  encoder tracks that entire range and orders the cast before its use.
  The tile sizes and accumulation precision stay unchanged. See the
  [allocation and bit parity tests](../../../Tests/LlamaCpp/PrefillTileTests.swift).
- [metallib-fallback.patch](metallib-fallback.patch) selects the combined
  library only after Metal loads it successfully. A failed load keeps
  per-kernel lookup and compiles the bundled sources. The separate tensor
  library retains its device-specific path. The [packaging check](../../../Scripts/verify_precompiled_metal.py)
  compares synthetic outputs from the source, binary and recovery paths.
- [sparse-scratch.patch](sparse-scratch.patch) removes the unused dense
  FP16 staging buffer only when the Metal vector dispatch can gather
  finite mask entries and dequantize inline. Dense and explicit row lists
  keep their original scratch allocation. See
  [sparse tests](../../../Tests/LlamaCpp/SparseScratchTests.swift).

- [assistant-metal.patch](assistant-metal.patch) contains the GGUF
  assistant kernels and their dispatch, graph sizing, ordering and
  fallback checks. Gemma R4 uses packed matrix tiles, vector projections,
  grouped attention and a residual RMS fusion. MiniCPM5 uses its own
  expert projections and reduction, plus dense Q8_0 tiles and attention.
  The expert histogram also serves Swift-Qwen4. Keep the matching
  [entry point inventory](../../../App/Scripts/VerifyMetalLibrary.swift)
  and [GPU parity fixtures](../../../Scripts/verify_precompiled_metal.py)
  with any changes to this patch.
- [iq-prefill.patch](iq-prefill.patch) follows the K2 patch. It covers dense
  IQ1_S, IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS and IQ3_S projections on M1 Max
  with at least 2,048 inputs and outputs. Above 64 tokens, four SIMD groups
  of 32 tokens share each unpacked tile of 32 rows. At 17–64 tokens, one SIMD
  group unpacks 8 rows, or 16 from 8,192 outputs, for all tokens. The
  activations are converted and packed once per operation. The buffer planner
  accounts for that scratch, at most 32 MiB plus alignment, and the weights
  need none. The rule reads the GPU, format and shape, never the model.
  Routed experts and all other devices, shapes and batches keep their
  kernels. K order, half operands and FP32 accumulation are unchanged. See the
  [parity, boundary and fallback tests](../../../Tests/LlamaCpp/IQPrefillTests.swift).
- [iq-decode.patch](iq-decode.patch) also follows the K2 patch. It adds six
  entry points, `kernel_mul_mv_<type>_f32_packed`, for one token times a
  dense matrix in the same formats, and changes no existing kernel. They
  read codebook bytes as subnormal halves, set four signs with one XOR from
  a per-threadgroup static sign lookup table (up to 1 KiB for signed
  formats; skipped for unsigned IQ1_S), and stage the codebook once per
  threadgroup next to the partial sums in dynamic threadgroup memory (up to
  12 KiB dynamic, 13 KiB combined). Fast math is off, and products, sums
  and fused steps keep the compiled order of the generic kernels.
  Activations must stay below 2^104.
- [iq-decode-dispatch.patch](iq-decode-dispatch.patch) selects those kernels
  on M1 Max from 1,024 inputs and 2,048 outputs. Apply it after both other
  IQ patches: `iq-prefill.patch` defines the format check it calls and adds
  the library markers next to its own. Keep the codebook sizes, rows, SIMD
  groups and dynamic threadgroup memory, at most 12 KiB (up to 13 KiB
  combined with the kernels' up to 1 KiB static sign table), in sync with
  the kernels. No device memory is reserved. Other devices, shapes and
  batches keep the generic kernels, and so does a missing or undersized
  pipeline. Update the entry point inventory and parity fixtures above with
  any IQ patch. See the
  [scalar, parity and dispatch tests](../../../Tests/LlamaCpp/IQDecodeTests.swift).

## Re-vendoring and checking

[patches.txt](patches.txt) is the ordered list used by the vendor script.
Run `python3 -B Scripts/check_engine_source.py` to verify the local engine
without an upstream checkout. It checks the patch chain against the pinned
source digests. The [GGUF guide](../../../docs/GGUF_BENCHMARKS.md) covers
comparing release binaries.

From the repository root, with a llama.cpp checkout at the pin:

```bash
Sources/LlamaCpp/vendoring/vendor.sh /path/to/llama.cpp --check
```

prints `vendored llama.cpp matches …` and exits 0 when every vendored file
equals the pin plus the declared patches. Without `--check` it rewrites the vendored files and the
manifest (and leaves our own files alone). The script refuses a checkout at any
other commit.
