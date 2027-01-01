# Open Source Licenses

Mference is licensed under the [MIT License](LICENSE). It does not relicense
model weights or the open source software listed here.

This file records the dependency review performed on 2026-08-09. It is an
attribution aid, not legal advice. Anyone distributing a compiled product must
also preserve the license and NOTICE material required by the exact dependency
versions included in that product.

Includes modified portions of [TurboFieldfare](https://github.com/drumih/turbo-fieldfare), copyright its contributors, [Apache License 2.0](LICENSE-APACHE).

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
[Mezzo 12B](https://huggingface.co/LordNeel/Mference-Mezzo-12B-GGUF)
and its image encoder. Mezzo is a modified version of Google DeepMind’s
[Gemma 4 12B IT](https://huggingface.co/google/gemma-4-12B-it), released under
the [Apache License 2.0](LICENSE-APACHE). See the accompanying
`Gemma.txt` for the modification notice.

- `gemma4-12b-mference-v2-r4-Q4_K_M.gguf` (7,381,377,792 bytes)
  has SHA-256 `353689371aa274a6f697d68e81894b2909449139fdc817c9c96b9fd15cd91fa5`.
- `gemma4-12b-mference-v2-r4-mmproj-F16.gguf` (122,031,040 bytes)
  has SHA-256 `c98c069a7979eebb2b76429876b0d907d0f4153a0ac73458dc6f12e1c79f45d6`.

The optional text models download only on request.
[Swift-Qwen4 35B-A3B](https://huggingface.co/ukisai/Swift-Qwen4-35B-A3B-GGUF)
uses the main file from the IQ2_S directory at revision
`660ec6cb76afef682697c24d03c331ee2d9c0d05`. Existing installations can
keep the second file from that directory as the IQ4_NL table. New downloads
pair the same main file with the Q1_0 table from
[kineticforge/Particle-Qwen4-35B-A3B-IQ2-Q1-PLE](https://huggingface.co/kineticforge/Particle-Qwen4-35B-A3B-IQ2-Q1-PLE)
at revision `a08bdcb1eb48f953a8c49869fe9cf86732978e04`. Both repositories
list the Apache License 2.0.

- `Swift-Qwen4-35B-A3B-IQ2_S-00001-of-00002.gguf` (14,020,075,488 bytes)
  has SHA-256 `db810cf9580d04ed27683fe675c56eb771a469e1ece200b28391f2bb2a06aee0`.
- `Qwen4-35B-A3B-PLE-Q1_0.gguf` (2,880,064,704 bytes)
  has SHA-256 `a741ec2df23849e89726c7a2bef845ca1b40c3db09e5a192106d5e4f7833926b`.
- `Swift-Qwen4-35B-A3B-IQ2_S-00002-of-00002.gguf` (11,520,258,240 bytes)
  has SHA-256 `419b93856e79a6f2338160d98d3b6b75042c57786af92c3010405b7b808dc4b4`.

MiniCPM5 15B uses one file:

- `MiniCPM5-15B-A2.5B-Q4_K_M.gguf` from revision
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

[Pico 3.7B](https://huggingface.co/LordNeel/Mference-Pico-3.7B-GGUF) is a
modified version of [IFM K2-Horizon 3.7B](https://huggingface.co/IFM/K2-Horizon-3.7B)
under the [Apache License 2.0](LICENSE-APACHE). The app downloads
`K2-Horizon-3.7B-Pareto-Q5_K_M.gguf` from revision
`c0804d59f182da8698079c08ea2ae0c8adbb94ff`, 3,643,791,776 bytes, SHA-256
`460f86b87e23f4f2edc2e8d0a8ab757b4c994f4b2f314d29b3ae0db6e6a8854a`.

Alto 30B uses one file:

- `Muse-Glimmer-1.5-30B-Exact-QAD-2.5bpw.gguf` from revision
  `e1acb714c8a8d504c0c7b0c8d11457086208e3d2` of
  [`LordNeel/Mference-Alto-30B-GGUF`](https://huggingface.co/LordNeel/Mference-Alto-30B-GGUF),
  8,932,520,992 bytes, SHA-256
  `75661a83ca8b5f466451957d69255d402f60f49ba0eec6c62f29532e22808b38`. It is a
  modified copy, an Exact-QAD 2.5 bpw quantization, of Meta's
  [Muse Glimmer 1.5 30B](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B),
  whose model card declares `license: apache-2.0`. The GGUF's own
  `general.license` is `apache-2.0` too; its repository has no model card at
  that revision.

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

## Muse Glimmer 1.5 GGUF chat template test fixture

`Tests/MferenceEngine/MuseTemplateFixture.swift` embeds a modified excerpt of
the chat template stored in the `tokenizer.chat_template` metadata of
`Muse-Glimmer-1.5-30B-Exact-QAD-2.5bpw.gguf`, revision
`e1acb714c8a8d504c0c7b0c8d11457086208e3d2` of
[`LordNeel/Mference-Alto-30B-GGUF`](https://huggingface.co/LordNeel/Mference-Alto-30B-GGUF).
The GGUF's `general.license` is `apache-2.0`
([LICENSE-APACHE](LICENSE-APACHE)). The full template, SHA-256
`ea996e9c9830d740c1527fbd51a3dd88ef2633bbfce9a6e969b2d617af5f5be3`, is
byte-identical to `chat_template.jinja` in revision
`4bc2b4050e6e7ea0d989131dbe55d7eb5b1a72aa` of Meta's
[`meta-models/Muse-Glimmer-1.5-30B`](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B).

Mference contributors changed the template for the excerpt. They deleted its
comments, its blank lines and the branches for namespace and deferred tools,
content given as parts (images, video and text), timestamps, `response_format`
and recipients other than the user, and made one `elif` that followed a deleted
branch an `if`. The fixture's renders are of the full template, by Hugging Face
transformers' template compiler (`Scripts/muse_template_oracle.py`). Model
weights are not bundled with Mference.

## The Mac app

The app in `App/` is its own Swift package with its own
[`Package.resolved`](App/Package.resolved). Beyond the engine graph below, it
adds five packages. All have license texts in the installed app under
`Contents/Resources/Licenses/`.

| Package | Version | License in locked checkout |
| --- | --- | --- |
| [FluidAudio](https://github.com/FluidInference/FluidAudio) | 0.18.4 (traits `Diarizer`) | Apache-2.0 |
| [Sparkle](https://github.com/sparkle-project/Sparkle) | 2.10.1 | See the bundled terms under `Licenses/sparkle/` |
| [MCP Swift SDK](https://github.com/modelcontextprotocol/swift-sdk) | 1.0.0 | Apache-2.0 and MIT during relicensing |
| [swift-log](https://github.com/apple/swift-log) | 1.18.0 | Apache-2.0 with upstream NOTICE |
| [Yams](https://github.com/jpsim/Yams) | 6.4.1 | MIT |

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

### libyaml in Yams

Yams includes [libyaml 0.2.7](https://github.com/yaml/libyaml/blob/0.2.7/License) in its CYaml target.

```text
Copyright (c) 2017-2020 Ingy döt Net
Copyright (c) 2006-2016 Kirill Simonov

Permission is hereby granted, free of charge, to any person obtaining a copy of
this software and associated documentation files (the "Software"), to deal in
the Software without restriction, including without limitation the rights to
use, copy, modify, merge, publish, distribute, sublicense, and/or sell copies
of the Software, and to permit persons to whom the Software is furnished to do
so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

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
