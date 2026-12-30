# Runtime controls

`MferenceServer` exposes generation controls on each request and load-time
controls on its command line. The Mac app sets its own values, following its
[GGUF memory policy](ENGINE.md#adaptive-text-windows-in-mference). Both run
the same five models: Gemma 4 12B R4, MiniCPM5 15B, Swift-Qwen4 35B, Pico
and Muse.

## Generation controls

These are fields of a Chat Completions request. They apply to that request
and need no reload. A value in the request wins over the default.

| Control | Field | Values | Default | Effect |
| --- | --- | --- | --- | --- |
| Maximum response | `max_tokens` or `max_completion_tokens` | 1 up to the remaining context | See [the server guide](OPENAI_SERVER.md#supported-api) | Caps generated tokens, including reasoning. A limit reached during reasoning can leave the visible answer empty. |
| Thinking | `reasoning_effort`, or `chat_template_kwargs.enable_thinking` | `none`, `low`, `medium`, `xhigh`; true or false. Muse: `low`, `medium`, `high`, `xhigh`; no `none` or false | The model's own chat template (`xhigh` on Muse) | See [thinking per model](OPENAI_SERVER.md#thinking). An explicit effort wins. |
| Temperature | `temperature` | 0...2 | 0.8 | `0` is greedy; positive values sample. |
| Top-K | `top_k` | 0 (off) or 1...256 | 40 | Keeps at most K candidates. |
| Top-P | `top_p` | 0.01...1 | 0.95 | Keeps the nucleus after Top-K, normalized over that candidate set. |
| Min-P | `min_p` | 0...1 | 0.05 | Removes candidates below this fraction of the peak probability, before temperature. `0` disables it. |
| Repetition penalty | `repetition_penalty` or `repeat_penalty` | Positive finite | 1 | Divides positive seen-token logits and multiplies nonpositive ones. |
| Presence penalty | `presence_penalty` | -2...2 | 0 | Subtracts once per seen token, after repetition penalty. |
| Frequency penalty | `frequency_penalty` | -2...2 | 0 | Subtracts the penalty times each token's count. |
| Penalty window | `repeat_last_n` | -1 or nonnegative | 64 | All penalties use the most recent N prompt and generated tokens. `0` disables penalties; `-1` uses all current history. |
| Seed | `seed` | Integer | Random | Repeats a sampled answer with the same build, model and request. |

The chain is repetition, frequency and presence penalties, then Top-K, Top-P,
Min-P and temperature. With positive temperature, a Top-P below `1` requires
Top-K between `1` and `256`. To disable all truncation controls, send
`top_k: 0`, `top_p: 1` and `min_p: 0`.

## Load-time controls

These are `MferenceServer` flags. Changing one needs a server restart.

| Control | Flag | Values | Default | Effect |
| --- | --- | --- | --- | --- |
| Model library | `--library [dir]` | Repeatable directory | The default roots | Where to look for models. See [the model library](OPENAI_SERVER.md#the-model-library). |
| Model at startup | `--model <file.gguf>` | One supported model file | None | Loads the model at startup instead of with the first request. |
| Maximum context | `--max-context` | Tokens, or `max` | 32,768 | Includes prompt and reply. The window is the smallest of the given number, 32,768 and the model's own limit, even with `max`. |
| App memory policy | `--app-gguf` | Present or absent | Absent | Uses the Mac app's KV format and growing context. It cannot be combined with `--max-context`. |
| Queue limit | `--queue-limit` | Count | 4 | Requests that may wait behind the running one. |
| Prompt cache | `--prompt-cache-mode` | `off`, `single-prefix`, `multi-prefix` | `multi-prefix` | Reuses the KV of the last conversation's prefix. A model keeps one prefix, so `multi-prefix` is served as `single-prefix`. See [prompt reuse](OPENAI_SERVER.md#prompt-reuse). |
| Prompt cache budget | `--prompt-cache-bytes` | Bytes, or `auto` | `auto` | RAM ceiling for the recurrent state kept beside the live prefix. `auto` is the smaller of 4 GiB and an eighth of physical memory with at least 24 GiB, 1 GiB from 16 GiB, and 0 below. `0` keeps none. |
| Listening address | `--bind`, `--port` | `loopback` or `tailnet`; 1...65535 | `loopback`, 8080 | See [start the server](OPENAI_SERVER.md#start-the-server). |

`MferenceServer --help` prints the same list. The `MFERENCE_*` environment
variables read in `Sources/` are diagnostic toggles, not supported controls.

### macOS interactivity mitigation

Before the first Metal device is created, Mference defaults
`AGX_RELAX_CDM_CTXSTORE_TIMEOUT` to `1`. This relaxes an AGX context-store
deadline that can terminate a long prefill command buffer as
`kIOGPUCommandBufferCallbackErrorImpactingInteractivity` on macOS 26. It is a
mitigation, not a guarantee: upstream reports failures with the setting
enabled too.

Export `AGX_RELAX_CDM_CTXSTORE_TIMEOUT=0` before launching the server to
restore stock driver behaviour; an explicit value is never overwritten.

## Read the results

Every completion carries a `timings` object with the prefill and decode
rates, and `usage.prompt_tokens_details.cached_tokens` counts reused prompt
tokens. To compare two engine builds, use the
[paired GGUF protocol](GGUF_BENCHMARKS.md). A run with changed controls must
name the changed setting. A measured result is a data point, not a
performance ceiling.
