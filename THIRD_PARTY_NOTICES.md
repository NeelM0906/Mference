# Third-party software and model terms

Mference is licensed under the [MIT License](LICENSE). It does not relicense
model weights or third-party packages.

## TurboFieldfare

Mference's runtime, installer, and application code are derived from
[TurboFieldfare](https://github.com/drumih/turbo-fieldfare) by Andrey
Mikhaylov and contributors, copyright its contributors and licensed under the
[Apache License 2.0](LICENSE-APACHE). The derived portions remain governed by
that license, not by the MIT License in [LICENSE](LICENSE).

Significant changes from the original include: the Mference rebrand throughout;
support for Qwen 3.6, Qwen 3.8 27B, Maple, MiniCPM5-2B, MiniCPM5-1B, and
Inkling 2 Mini across architecture configuration, streaming installation, Metal
kernels, forward runners, tokenization, and products; model-derived kernel
specialization; and expanded validation and performance documentation.

This file records the dependency review performed on 2026-08-09. It is an
attribution aid, not legal advice. Anyone distributing a compiled product must
also preserve the license and NOTICE material required by the exact dependency
versions included in that product.

## Apple MLX and DeepGrove MLX-LM

Maple's shape-specific Metal arithmetic, including vector SDPA, was adapted
from Apple MLX 0.32.0 and the Maple model implementation in
[`deepgrove-ai/mlx-lm-deepgrove`](https://github.com/deepgrove-ai/mlx-lm-deepgrove)
at revision `eba96c16158f032821b0bf374ea1421cfddef0a9`. Both upstream trees
carry the MIT license. The applicable Apple and DeepGrove copyright notices
are preserved in [`LICENSE-MLX`](LICENSE-MLX).

Gemma QAT's router reduction in `Sources/Mference/Metal/MoE/moe.metal` and
`Sources/Mference/Metal/Prefill/prefill.metal` adapts MLX 0.32.2's `gemv.h`
reduction order to Mference's dispatch. These portions also use the MIT
license; see [`LICENSE-MLX`](LICENSE-MLX).

The QAT affine projection helper in those same files and in
`Sources/Mference/Metal/TensorCore/tensorops.metal` follows MLX 0.32.2's
`quantized.h` FP16 input summation and SIMD accumulation order. These portions
also use the MIT license; see [`LICENSE-MLX`](LICENSE-MLX).

## ggml (llama.cpp)

The `LlamaCpp` target (`Sources/LlamaCpp`) vendors source files of llama.cpp
at commit `74e7f44650e264c311e777cd894e24f9847dc050`, byte-identical to upstream and relocated only (public
headers gathered into `include/`): ggml's core, CPU (Apple arm64) and Metal
backends with the Metal kernel sources, libllama, and the part of `common/`
that speculative decoding links against. `Sources/LlamaCpp/vendoring/vendor.sh`
copies them and verifies them against `vendoring/UPSTREAM.sha256`; three
version and build-info files are generated from upstream's templates. llama.cpp
is under the same MIT license as ggml, with the ggml authors' notice preserved
in [`LICENSE-GGML`](LICENSE-GGML) and in
[`Sources/LlamaCpp/vendoring/LICENSE-llama.cpp`](Sources/LlamaCpp/vendoring/LICENSE-llama.cpp).
Individual vendored files carry further notices of their own, kept unchanged
in the files: for example `ggml/src/ggml-cpu/llamafile/sgemm.cpp` (Mozilla
Foundation, MIT) and the YaRN RoPE code (Jeffrey Quesnelle and Bowen Peng,
MIT).

## nlohmann/json

`Sources/LlamaCpp/vendor/nlohmann/json.hpp` and `json_fwd.hpp` are JSON for
Modern C++ by Niels Lohmann, as vendored by llama.cpp at the commit above,
under the MIT license; its copyright notice is preserved in
[`Sources/LlamaCpp/vendoring/LICENSE-nlohmann-json`](Sources/LlamaCpp/vendoring/LICENSE-nlohmann-json).

## Model weights

The source repository excludes model weights. The offline Mac installer supplies
Mference's modified [Gemma 4 12B IT](https://huggingface.co/google/gemma-4-12B-it)
and its image encoder. Google DeepMind released the base checkpoint under the
[Apache License 2.0](LICENSE-APACHE). Mference contributors applied reinforcement
learning and supervised replay to obtain revision R4. See the accompanying
`Gemma.txt` for the modification notice.

- `gemma4-12b-mference-v2-r4-Q4_K_M.gguf` (7,381,377,792 bytes)
  has SHA-256 `353689371aa274a6f697d68e81894b2909449139fdc817c9c96b9fd15cd91fa5`.
- `gemma4-12b-mference-v2-r4-mmproj-F16.gguf` (122,031,040 bytes)
  has SHA-256 `c98c069a7979eebb2b76429876b0d907d0f4153a0ac73458dc6f12e1c79f45d6`.

The two optional text models download only on request. The MiniCPM5 15B
Q4_K_M source is recorded below. [Swift-Qwen4 35B-A3B](https://huggingface.co/ukisai/Swift-Qwen4-35B-A3B-GGUF)
uses both files from the IQ2_S directory at revision
`660ec6cb76afef682697c24d03c331ee2d9c0d05`. Its model card lists the Apache
License 2.0.

- `Swift-Qwen4-35B-A3B-IQ2_S-00001-of-00002.gguf` (14,020,075,488 bytes)
  has SHA-256 `db810cf9580d04ed27683fe675c56eb771a469e1ece200b28391f2bb2a06aee0`.
- `Swift-Qwen4-35B-A3B-IQ2_S-00002-of-00002.gguf` (11,520,258,240 bytes)
  has SHA-256 `419b93856e79a6f2338160d98d3b6b75042c57786af92c3010405b7b808dc4b4`.

### Developer checkpoints and fixtures

The remaining entries also cover historical checkpoints, command-line
tools and test fixtures. The Mac app offers only the three models above.
The separate command-line installer downloads and repacks native
checkpoints locally.

Qwen 3.6: revision `38740b847e4cb78f352aba30aa41c76e08e6eb46` of
[`mlx-community/Qwen3.6-35B-A3B-4bit`](https://huggingface.co/mlx-community/Qwen3.6-35B-A3B-4bit),
a quantization of Alibaba's
[Qwen3.6-35B-A3B](https://huggingface.co/Qwen/Qwen3.6-35B-A3B) checkpoint, whose
[license](https://huggingface.co/Qwen/Qwen3.6-35B-A3B/blob/main/LICENSE)
governs those weights.

Maple Preview: revision `361db5da5e74ff6fcdd852d478e1f266ce11013a` of
[`deepgrove/maple-preview-2bit-mlx`](https://huggingface.co/deepgrove/maple-preview-2bit-mlx).
The installer verifies its source-index SHA-256
`56000110535c5023b43209a5c142035e12c1cde7b1118759cc9f86335d46ef95`.
The original checkpoint, [`deepgrove/maple-preview`](https://huggingface.co/deepgrove/maple-preview),
declares the MIT license. The pinned 2-bit revision has no model card; the
repository's current main branch adds one declaring `license: mit`, as read
on 2026-11-25. Mference makes no grant of rights to those weights.

Inkling 2 Mini: revision `45fd08764f2b0bf16b03a5483a80e5c7aaec8772` of
[`unsloth/Inkling-2-Mini-GGUF`](https://huggingface.co/unsloth/Inkling-2-Mini-GGUF),
the file `Mainline_Support/Inkling-2-Mini-UD-Q4_K_XL.gguf_file` (17,629,760,736
bytes, SHA-256
`e64276656f072e9b2197a61723667cbdb71da66a716ffd966e572c21088f3cd3`), a
quantization of Thinking Machines'
[Inkling 2 Mini](https://huggingface.co/thinkingmachines/Inkling-2-Mini). The
installer copies every tensor unchanged. Both model cards declare
`license: apache-2.0` (Thinking Machines' with a `license_link` to the
[Apache License 2.0](https://www.apache.org/licenses/LICENSE-2.0)), as read
from their main branches on 2026-11-23 and not re-checked at the pinned
revision; the GGUF's own metadata declares no license. The terms on the
pinned repository and on the original checkpoint govern those weights, and
Mference makes no grant of rights to them.

MiniCPM5-2B: revision `cd199ce3ee67549c42ef7372f809f2c63599a3e9` of
[`openbmb/MiniCPM5-2B`](https://huggingface.co/openbmb/MiniCPM5-2B), the
vendor's own BF16 upload, quantized to INT4 affine group-64 at install; the
installer verifies its source-index SHA-256
`6d839cd76e8395de548a0e6cc310386f66d1ecbb2c75d198a8dfd3d70892b756`. OpenBMB
publishes the model and its weights under the
[Apache License 2.0](https://github.com/OpenBMB/MiniCPM/blob/main/LICENSE)
(`license: apache-2.0` in the model card). The W2.1b quantizer-quality control,
revision `35ac38ee7bdb0bf7fa748d0700eeb6d6675760a3` of
[`openbmb/MiniCPM5-2B-MLX`](https://huggingface.co/openbmb/MiniCPM5-2B-MLX)
(index SHA-256 `ccf202e0a06fe3c7eb8f354cfb29412a5e64956ad895413d4d9267ae4b3a6045`),
is the vendor's own conversion under the same license. No reference code was
imported for this family: its architecture was read from
`transformers` v5.6.2 (Apache-2.0) and nothing was copied from it.

MiniCPM5-1B: revision `c973e24a2c77861038301f4e27d1b34a5931fc91` of
[`openbmb/MiniCPM5-1B-MLX`](https://huggingface.co/openbmb/MiniCPM5-1B-MLX),
the vendor's own MLX INT4 affine group-64 conversion, installed with its
quantized bytes copied unchanged; the installer verifies its source-index
SHA-256 `b9f00d16700ba0dd01bbd72d270080757355ddf41fbe678620a93dc39d5c8639`.
OpenBMB publishes it under the same
[Apache License 2.0](https://github.com/OpenBMB/MiniCPM/blob/main/LICENSE)
(`license: apache-2.0` in the model card). The 1B chat-template fixture
(`Tests/Mference/Core/Tokenization/Fixtures/MiniCPM5_1BTokenizer/chat_template.jinja`)
is the vendor's template from that revision, unchanged; no reference code was
imported.

The following GGUF objects are read directly by `LlamaCpp`. Their entries
record the original Hugging Face LFS digests, including older app pins.

- Quick: `Qwen3.5-4B-UD-Q4_K_XL.gguf` from revision
  `e87f176479d0855a907a41277aca2f8ee7a09523` of
  [`unsloth/Qwen3.5-4B-GGUF`](https://huggingface.co/unsloth/Qwen3.5-4B-GGUF),
  2,912,109,728 bytes, SHA-256
  `b252c5610a42ca82d20fe2a12813e9d069eed89292907e26c783eeb0bc961bc7`. Its
  model card declares `license: apache-2.0`, a quantization of Alibaba's
  [Qwen3.5-4B](https://huggingface.co/Qwen/Qwen3.5-4B).
- Deep: `Qwen3.8-27B-GSQ-RCO-IQ3_S-mtp.gguf` from revision
  `d562806dbafae37109975e970aae91b43e73b440` of
  [`ISTA-DASLab/Qwen3.8-27B-GSQ-RCO-GGUF`](https://huggingface.co/ISTA-DASLab/Qwen3.8-27B-GSQ-RCO-GGUF),
  12,120,016,960 bytes, SHA-256
  `58fd826723939933dc86f45b7fe04545cbc2de1c70f6fe2cdd3858c87a98c12f`. Its
  model card declares `license: apache-2.0`, a quantization of Alibaba's
  [Qwen3.8-27B](https://huggingface.co/Qwen/Qwen3.8-27B).
- Bonsai: `Ternary-Bonsai-2.5-27B-Q2_0-mtp.gguf` from revision
  `28a7093cc25bc151cc2b284c5570f12ce343fdcf` of
  [`prism-ml/Ternary-Bonsai-2.5-27B-GGUF`](https://huggingface.co/prism-ml/Ternary-Bonsai-2.5-27B-GGUF),
  7,912,178,944 bytes, SHA-256
  `b0f83de8481c3200c529aef5fb495dbfedf2a4a3f017f7a3ea0a69c67be1d306`. Its
  model card declares `license: apache-2.0` (with a `NOTICE.txt` on the
  provenance of its draft head), PrismML's ternary model built from Alibaba's
  [Qwen3.8-27B](https://huggingface.co/Qwen/Qwen3.8-27B).
- MiniCPM5 15B: `MiniCPM5-15B-A2.5B-Q4_K_M.gguf` from revision
  `8af4eab0f09d09d81cfcaaa5b6e6b85be3ee128a` of
  [`bartowski/MiniCPM5-15B-A2.5B-GGUF`](https://huggingface.co/bartowski/MiniCPM5-15B-A2.5B-GGUF),
  9,775,936,800 bytes, SHA-256
  `ccf8adba767a0a9ab9314379fb6f0d73ccb099e65491879b9f7386a7f6100b27`. Its
  model card declares `license: apache-2.0`, an imatrix quantization of
  OpenBMB's [MiniCPM5-15B-A2.5B](https://huggingface.co/openbmb/MiniCPM5-15B-A2.5B).
  Its chat-template test fixture
  (`Tests/MferenceEngine/MiniCPM5MoETemplateFixture.swift`) is the vendor's
  `chat_template.jinja` from revision
  `7fb38b9e63b56bf2bf9558a961bccca65fc2d2b6` of `openbmb/MiniCPM5-15B-A2.5B`,
  unchanged.

These legacy vision projectors were checked on 2026-11-24. They are
separate from the Gemma encoder shipped in the Mac installer.

- Quick's: `mmproj-F16.gguf`, 672,423,616 bytes, SHA-256
  `cd88edcf8d031894960bb0c9c5b9b7e1fea6ebee02b9f7ce925a00d12891f864`
  (the app saves it as `Qwen3.5-4B-mmproj-F16.gguf`), the vision tower of
  Qwen3.5-4B under the same licence.
- Deep's: `mmproj-Qwen3.8-27B-BF16.gguf`, 931,146,528 bytes, SHA-256
  `13cb7bebccbd04afc8f4090cb949ecf8937cdf7377c5799b1a0c594e7c0d3e16`, the
  vision tower of Qwen3.8-27B under the same licence.
- Bonsai's: `Ternary-Bonsai-2.5-27B-mmproj-Q8_0.gguf`, 629,246,976 bytes,
  SHA-256 `6807ede61d570bb86ba34b756a0fa109edc33668604de867c6ea6d8f1d631903`
  (checked 2026-11-25), its vision tower under the same licence.

The Mac app's Find (content search) downloads one more GGUF when the person
turns Find on, and a second when they turn on Settings › Find › Photos, video
and audio, both checked the same way on 2026-11-19:

- Find's search model: `embeddinggemma-2-Q8_0.gguf` from revision
  `6ea3e3a309d12a4779cfda98b8c19800d2d5da71` of
  [`ggml-org/embeddinggemma-2-GGUF`](https://huggingface.co/ggml-org/embeddinggemma-2-GGUF),
  309,855,456 bytes, SHA-256
  `2188ac1deca4b77dffefd603c2776a9d76d9d74ec01841392982ebb840b09135`. It is
  the text part of Google's
  [EmbeddingGemma 2](https://huggingface.co/google/embeddinggemma-2), whose
  model card and the GGUF repository both declare `license: apache-2.0`.
- Find's image and audio encoders: `mmproj-embeddinggemma-2-Q8_0.gguf` from
  the same revision of the same repository, 554,821,056 bytes, SHA-256
  `0531309472a6bc6f4b146c3736eee7795ec9db1903c25490d3c937490cef6dd8`, the
  vision and audio towers of the same model, under the same licence.

Downloaded weights remain a separate work governed by their source terms. Do
not redistribute weights as part of Mference releases.

## Qwen3.5 GGUF chat template test fixture

`Tests/MferenceEngine/LlamaChatTemplateFixtures.swift` embeds the chat
template stored in the `tokenizer.chat_template` metadata of
`Qwen3.5-4B-UD-Q4_K_XL.gguf`, revision
`e87f176479d0855a907a41277aca2f8ee7a09523` of
[`unsloth/Qwen3.5-4B-GGUF`](https://huggingface.co/unsloth/Qwen3.5-4B-GGUF),
whose model card declares `license: apache-2.0`, together with that template's
renders by llama.cpp at commit `b1b770d90d94cad9e9ea5b993bdbc383a522fb28`.
Model weights are not bundled with Mference.

## Qwen4 GGUF chat template test fixture

`Tests/MferenceEngine/Qwen4TemplateFixtures.swift` embeds the chat template
stored in the `tokenizer.chat_template` metadata of
`UD-IQ3_S/Qwen4-35B-A3B-UD-IQ3_S-00001-of-00002.gguf`, revision
`baa46a43ed24a6d0a8f058087cab2cae7f4e84cd` of
[`unsloth/Qwen4-35B-A3B-GGUF`](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF),
whose model card declares `license: apache-2.0`, together with that template's
renders by Hugging Face transformers' template compiler
(`Scripts/qwen4_template_oracle.py`). Model weights are not bundled with
Mference.

## Swift-Qwen template test fixture

`Tests/Mference/Core/Tokenization/Fixtures/SwiftQwenTemplate/chat_template.jinja`
is from `ukisai/Swift-Qwen3.8-27b`, revision
`1b30aaaf753fe5c1cb51ada2ea0367a53445359c`. The source model card identifies
Swift Open License 1.0. See the
[pinned upstream repository](https://huggingface.co/ukisai/Swift-Qwen3.8-27b/tree/1b30aaaf753fe5c1cb51ada2ea0367a53445359c)
for attribution and terms. Model weights are not bundled with Mference.

## The Mac app

The app in `App/` is its own Swift package with its own
[`Package.resolved`](App/Package.resolved). Beyond the engine graph below, it
adds two packages. Both have license texts in the installed app under
`Contents/Resources/Licenses/`.

| Package | Version | License in locked checkout |
| --- | --- | --- |
| [FluidAudio](https://github.com/FluidInference/FluidAudio) | 0.18.4 (traits `Diarizer`) | Apache-2.0 |
| [Sparkle](https://github.com/sparkle-project/Sparkle) | 2.10.1 | See the bundled terms under `Licenses/sparkle/` |

FluidAudio's manifest also declares the prebuilt `NemoTextProcessing`
xcframework (from `FluidInference/text-processing-rs`). With the traits above
the app does not link it, but SwiftPM downloads it during resolution.

The app bundles two third-party components, each pinned by SHA-256:

- [SearXNG](https://github.com/searxng/searxng), AGPL-3.0-or-later, run
  unmodified as a separate local process, with CPython from
  python-build-standalone (PSF licence) and its wheels. The exact source and
  licence texts ship inside the app; see
  [`App/Resources/SearXNG/SOURCES.md`](App/Resources/SearXNG/SOURCES.md).
- [Geist](https://github.com/vercel/geist-font) v1.9.2, SIL Open Font
  License 1.1, with `OFL.txt` alongside; see
  [`App/Resources/Fonts/SOURCES.md`](App/Resources/Fonts/SOURCES.md).

Notes downloads its speech models only on request; none is bundled. The pins
and full attribution are in
[`App/Resources/Speech/SOURCES.md`](App/Resources/Speech/SOURCES.md):

- Fluid Speech Pro (Core ML), `FluidVoice-Labs/fluid-speech-pro-coreml`,
  CC BY 4.0. Required credit: **"Fluid Speech Pro by FluidVoice"**, built on
  NVIDIA Parakeet TDT 0.6B v3 and Moondream Parakeet Ultra (both CC BY 4.0).
- Silero VAD (Core ML), `FluidInference/silero-vad-coreml`, MIT.
- Speaker labels (optional): the pyannote Community-1 diarization set,
  `FluidInference/speaker-diarization-coreml`, CC BY 4.0 (pyannote,
  WeSpeaker, BUT Speech@FIT and Fluid Inference; modified Core ML
  conversions), and LS-EEND, `FluidInference/ls-eend-coreml`, MIT.

## Swift package graph

The following table covers the complete graph reported by
`swift package show-dependencies` from the checked-in
[`Package.resolved`](Package.resolved). Remote revisions are recorded there;
the local Jinja snapshot records its revision and patch in
[`Vendor/swift-jinja/README.md`](Vendor/swift-jinja/README.md).

| Package | Version | License in locked checkout |
| --- | --- | --- |
| [swift-transformers](https://github.com/huggingface/swift-transformers) | 1.3.3 | Apache-2.0 |
| [swift-jinja](https://github.com/huggingface/swift-jinja) | Local 2.5.1 snapshot with whitespace, null-rendering and keyword-name fixes | [Apache-2.0](Vendor/swift-jinja/LICENSE) |
| [swift-huggingface](https://github.com/huggingface/swift-huggingface) | 0.9.0 | Apache-2.0 |
| [EventSource](https://github.com/mattt/EventSource) | 1.4.1 | MIT |
| [swift-nio](https://github.com/apple/swift-nio) | 2.99.0 | Apache-2.0; upstream NOTICE applies |
| [swift-atomics](https://github.com/apple/swift-atomics) | 1.3.0 | Apache-2.0 with Runtime Library Exception |
| [swift-collections](https://github.com/apple/swift-collections) | 1.5.1 | Apache-2.0 with Runtime Library Exception |
| [swift-system](https://github.com/apple/swift-system) | 1.6.4 | Apache-2.0 with Runtime Library Exception |
| [swift-crypto](https://github.com/apple/swift-crypto) | 4.5.0 | Apache-2.0; upstream NOTICE applies |
| [swift-asn1](https://github.com/apple/swift-asn1) | 1.7.0 | Apache-2.0; upstream NOTICE applies |
| [yyjson](https://github.com/ibireme/yyjson) | 0.12.0 | MIT |

No copyleft or custom non-commercial license was found in this resolved graph.
The dependency license files remain authoritative. For binary distribution,
collect their license and NOTICE files from the exact revisions in
`Package.resolved`; do not treat this summary as a substitute for that bundle.
