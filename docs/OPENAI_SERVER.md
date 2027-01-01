# Local OpenAI-compatible server

`MferenceServer` exposes a local Chat Completions API for the five models
that run in the Mac app. A single process loads one model at a time and swaps
models when a client requests a different ID. It binds to `127.0.0.1` by default, or to the machine's exact
Tailscale IPv4 address with `--bind tailnet`. It has no application-level
authentication or TLS; do not expose it through a wildcard interface, proxy,
or tunnel.

## Start the server

Download a model in the app under **Settings › Models**: Pico on a Mac with at
least 8 GB, Gemma R4 or MiniCPM5 15B with at least 16 GB, or Swift-Qwen4 or
Muse with at least 32 GB. The [offline installer](../App/docs/OFFLINE_INSTALLER.md)
also places Gemma. You only need one installed model.

Quit the app before using the server. Follow the
[preflight checks](../AGENTS.md#test-rules) and check for existing processes.

```bash
pgrep -fl 'MferenceServer|MferencePackageTests|swiftpm-testing-helper|mlx_lm|mlx-lm|/Contents/MacOS/Mference($| )|MferenceMac'
```

If the command prints a match, do not start the server. Otherwise build the
server and inspect the catalog without loading weights.

```bash
swift build -c release --product MferenceServer
.build/release/MferenceServer --library --list-models
```

Check that the listing contains the expected [model ID](ENGINE.md#models-and-identifiers)
and file path. Start the server with an 8,192-token limit for prompt and reply.

```bash
.build/release/MferenceServer --library --port 8080 --max-context 8192
```

Wait for `MferenceServer ready` and keep the process running. The first
request loads the selected model. Adding `--model /path/to/model.gguf`
preloads it at startup. For a split model, name its first part.

If you intend to share every listed model with devices in your Tailnet,
use this command in place of the loopback launch.

```bash
.build/release/MferenceServer \
  --library \
  --bind tailnet \
  --port 8080 \
  --max-context 8192 \
  --queue-limit 32
```

This requires the `tailscale` CLI on `PATH`. The server binds only that one
address; it never binds a wildcard interface. If Tailscale is missing, not
running, or reports anything other than a single Tailscale IPv4 address, the
command fails instead of falling back to a broader interface. The startup line
prints the address it actually bound.

`--bind tailnet` is not authentication. Access is governed entirely by the
Tailnet ACL, and every device the ACL admits gets unauthenticated access to the
full API. The server still has no application-level authentication or TLS.

Check the loopback server from another terminal. The examples use Gemma R4.
If you installed a different model, use the exact ID from `/v1/models`
in each client. Muse rejects the `none` effort used here; start from the
[Muse example](#muse).

```bash
curl --silent --show-error http://127.0.0.1:8080/health
curl --silent --show-error http://127.0.0.1:8080/v1/models
curl --silent --show-error http://127.0.0.1:8080/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "gemma4-12b-mference-v2-r4-q4_k_m",
    "reasoning_effort": "none",
    "messages": [{"role": "user", "content": "Reply with exactly READY."}],
    "temperature": 0,
    "max_completion_tokens": 16
  }'
```

By default, the server runs one generation and queues up to four requests. Use
`--queue-limit` to change the queue size. Press Control-C to stop the server.

The server's catalog checks filenames, part sizes
and header metadata. The app and installer verify SHA-256 when installing.
If you supply the files yourself, check each digest against
[ProductWeights.swift](../Sources/MferenceEngine/ProductWeights.swift)
before use. For Swift-Qwen4, check the IQ2_S main file and its
[companion](ENGINE.md#product-allowlist). Check any Gemma projector too.

## Connect a client

The base URL is `http://127.0.0.1:8080/v1`. Some client libraries require an
API key, but the server ignores it.

Python:

```python
from openai import OpenAI

client = OpenAI(base_url="http://127.0.0.1:8080/v1", api_key="local")
response = client.chat.completions.create(
    model="gemma4-12b-mference-v2-r4-q4_k_m",
    reasoning_effort="none",
    messages=[{"role": "user", "content": "Say hello in one sentence."}],
)
print(response.choices[0].message.content)
```

OpenCode:

```json
{
  "$schema": "https://opencode.ai/config.json",
  "provider": {
    "mference": {
      "npm": "@ai-sdk/openai-compatible",
      "name": "Mference",
      "options": {
        "baseURL": "http://127.0.0.1:8080/v1",
        "apiKey": "local"
      },
      "models": {
        "gemma4-12b-mference-v2-r4-q4_k_m": {
          "name": "Gemma 4 12B · Mference R4"
        }
      }
    }
  }
}
```

Select `mference/gemma4-12b-mference-v2-r4-q4_k_m` in OpenCode.

### Muse

Muse accepts text only and always thinks. Set one of its
[effort levels](#thinking), or omit the field for `xhigh`. This request uses
the Python client above and offers one function:

```python
response = client.chat.completions.create(
    model="muse-glimmer-1.5-30b-exact-qad-2.5bpw",
    reasoning_effort="low",
    messages=[{"role": "user", "content": "What is the weather in Oslo?"}],
    tools=[{
        "type": "function",
        "function": {
            "name": "get_weather",
            "description": "Get the current weather in a city.",
            "parameters": {
                "type": "object",
                "properties": {"city": {"type": "string"}},
                "required": ["city"],
            },
        },
    }],
)
print(response.choices[0].message.tool_calls)
```

If Muse calls the function, your client decides whether to run it and
continues the [tool loop](#tool-calls).

## Prompt reuse

KV prefix reuse is on by default. Send the complete message history with
every request. When a request continues a retained conversation exactly, the
server reuses the verified KV prefix and reports the number of reused tokens in:

```text
usage.prompt_tokens_details.cached_tokens
```

`--prompt-cache-mode` selects how many prefixes are retained:

| Mode | Retains |
| --- | --- |
| `multi-prefix` (default) | As `single-prefix`: each model keeps one prefix. |
| `single-prefix` | The last finished turn. A different or incompatible history replaces it. |
| `off` | Nothing; every request prefills its whole prompt. |

The library server checks the token prefix before reusing text.
Gemma's compact attention window can force a fresh prefill after an edit.
A model retains at most one conversation
prefix and always processes the final prompt token. Edited history, media,
memory limits and interrupted requests can cause a miss. A zero byte budget
disables optional snapshots. Use `--prompt-cache-mode off` to disable reuse.

A continued turn is not byte-identical to prefilling the whole history from
scratch: its new tokens are prefilled as one short chunk, and earlier replies
stay as generated rather than re-rendered.

## Tool calls

The server can return OpenAI-style function calls, but it cannot authorize or
execute them. The client runs the tool loop:

1. Send function schemas in `tools`.
2. When `finish_reason` is `"tool_calls"`, inspect each function name and JSON
   argument object. Apply the client's normal permission checks before running
   the function.
3. Append the assistant message, including its unchanged `tool_calls` and any
   `reasoning_content`.
4. Append each result as a `role: "tool"` message. Its `tool_call_id` must
   match the call it resolves.
5. Send the complete history and tool schemas again.

The server accepts only function tools. Omit `tool_choice` or set it to `auto`
to allow calls. Set it to `none` to disable them. The server does not support
`required`, named tool selection, or `parallel_tool_calls: false`.
Muse writes calls in its own ATEM format. The server translates them to and
from these standard fields, so the loop is the same. For Muse, the function
names `self`, `user`, and `commentary` are reserved for assistant message
destinations and rejected with HTTP 400 on offered tools and historical
assistant calls; literal `tool` and other models are unaffected.

A malformed call fails the request. A history call whose arguments hold a
number that neither a signed 64-bit integer nor a double represents exactly
gets HTTP 400 (`invalid_tool_arguments`).

## The model library

The server scans for the supported models and serves them through the
[engine](ENGINE.md) (`EngineCatalog` and `EngineHost`).

- With a bare `--library`, or without the flag, it scans the default roots: the
  `Mference.libraryRoot` user default (or `MFERENCE_LIBRARY_ROOT`) if set,
  `~/llm-models`, the checkout's `scratch/`, and
  `~/Library/Application Support/Mference`. `--library <dir>` scans that root
  instead, and repeats; add a bare `--library` to keep the defaults too.
- Files are found directly in each root and in `~/llm-models/gguf`, by their
  exact names. Every skipped file is logged once on stderr with its reason.
- The IDs are the [same five as in the Mac app](ENGINE.md#models-and-identifiers).
  Pico requires at least 8 GiB. Gemma 4 12B R4 and MiniCPM5 15B require at
  least 16 GiB. Muse requires at least 32 GiB.
  Swift-Qwen4 IQ2_S requires at least 32 GiB and either the compact Q1_0
  table or the original IQ4_NL second shard beside the main file.
  A request for a skipped model gets `400 model_not_runnable`.
- `MferenceServer --list-models` prints what would be served, with
  engine, size and path, without loading anything or binding a port.
- The library is fixed at startup.

A request that names a model other than the resident one swaps it in process.
The running and queued generations finish first, the resident model is
released, and only then does the new one load, so peak memory is one model.
The request waits for the load rather than getting `503`. The first token
after a switch therefore takes seconds to tens of seconds. While a model loads, `/health` reports
`{"status":"loading","model":"…"}`. A failed load leaves nothing resident, and
the next request retries.

Prompt rendering and the context check run in the request's
turn, because the tokenizer belongs to the model being swapped in. A request
that waited behind another streaming generation therefore reports those
failures in-band (see [Errors](#errors)), and one that did not wait still gets
its real status.

## Errors

A refusal for current memory conditions is reported as
`insufficient_memory` with HTTP 503 before streaming starts, or as an
error frame if the response has already started. A shorter request
or freeing memory can help. A fixed physical memory floor is checked
separately during catalog discovery.

The prompt is rendered and checked against the context window before any
response is written, so an overlong prompt, an unknown model, an unsupported
parameter, an oversized body, or a full queue comes back as a JSON error
envelope with a real status code — `400`, `404`, `413`, `415`, or `429` — and
no stream is started. Asking for `"stream": true` does not change this.

A failure raised after that point cannot change the status, because a
streaming request already has `200` and the SSE head on the wire. It is
reported in-band instead: one frame carrying an `error` object, then
`data: [DONE]`, then a normal end of the chunked body.

```text
data: {"error":{"message":"generation failed","type":"server_error","code":"internal_error"}}

data: [DONE]

```

The frame carries the same envelope the blocking path would have returned, so
a failure that can only surface once generation is under way still names its
cause.

Treat any frame with an `error` key as fatal for that request; no
`finish_reason` chunk precedes it. The stream is never terminated by dropping
the connection, so a client that sees an aborted transport (`TypeError:
terminated` under undici, for example) should look for a dead server process
or its own timeout rather than a generation error.

## Server log

The server writes one line per request to stderr:

```text
[2026-07-31T17:03:10Z] request chatcmpl-f6a02587… started streaming=true
[2026-07-31T17:03:12Z] request chatcmpl-f6a02587… completed in 2.4s prompt=812 cached=768 completion=96 finish=stop
```

The start line is written before the model runs, so a long prefill — which
emits nothing for minutes — is distinguishable from a wedged server. The
completion line reports how much of the prompt the KV prefix supplied in
`cached`, matching `usage.prompt_tokens_details.cached_tokens`. The `prefill`
field reports computed prefill time, including any snapshot capture; request
latency also includes prefix matching and snapshot restoration.

A failed request logs the status it would have carried, whether or not a
stream had already committed `200`, along with the underlying error — which is
more detail than the response carries, since responses deliberately do not
leak runtime internals:

```text
[2026-07-31T17:09:32Z] request chatcmpl-b36dd1ed… failed status=400 streaming=true error=context_length_exceeded: prompt exceeds the configured context
```

## Supported API

Endpoints:

- `GET /health`
- `GET /v1/models`
- `POST /v1/chat/completions`

Each model in `GET /v1/models` carries `max_model_len`, the configured
context limit for prompt plus completion (`min(requested, 32768, native)`
or `min(32768, native)` when `--max-context` is omitted or `max`). This
comes from the catalog and startup flags, so listing loads nothing and
answers during a model load. It does not reflect runtime sizing: under
memory pressure Muse can load an unrequested default fixed window smaller
than 32,768, and `--app-gguf` can grow supported models up to 65,536
tokens while `max_model_len` remains 32,768.

Each model also carries `engine`, always `llama.cpp`. It is metadata for a
model picker and changes nothing else about the API.

Chat Completions supports JSON and Server-Sent Events responses. Set
`"stream": true` for streaming. Set
`"stream_options": {"include_usage": true}` to receive a final usage chunk.

Usage also includes
`completion_tokens_details.reasoning_tokens` and the Mference extension
`visible_tokens`. These count generated payload tokens in each channel,
including whitespace and buffered byte tokens, not re-tokenized rendered text.
They exclude channel markers, tool payloads and EOS; their sum need not equal
`completion_tokens`. `visible_tokens` is omitted when a string stop trims an
answer inside a token.

Every completion also carries a llama.cpp-style `timings` object, unasked: at
the top level of a JSON response, and on the last chunk of a stream (the usage
chunk when one was requested, otherwise the `finish_reason` chunk). It holds
`prompt_n` (computed prompt tokens), `cache_n` (tokens the KV prefix
supplied), `prompt_ms` and `prompt_per_second` for prefill, and `predicted_n`,
`predicted_ms` and `predicted_per_second` for decode.

Requests may contain system, developer, user, assistant, and tool messages.
Guidance must precede the conversation, and consecutive messages of the same
guidance role are merged into one block separated by a blank line. A
`developer` message is treated as a `system` message — it merges with adjacent
system guidance instead of rendering as its own block.
Exception: a model whose chat template reads the effort level rejects
`developer` messages in a request with a thinking control; use leading
`system` guidance instead. Muse has a native `developer` role, so neither
rule applies to it.
Supported options include `temperature`, `top_p`, `top_k`, `min_p`,
`presence_penalty`, `frequency_penalty`, `repetition_penalty` (alias
`repeat_penalty`), `repeat_last_n`, `seed`, `stop`, `max_tokens`,
`max_completion_tokens`, and function-tool fields. Conflicting repetition
aliases are rejected.

All five models default to temperature `0.8`, Top-K `40`, Top-P `0.95`, Min-P
`0.05`, repetition penalty `1.0`, presence/frequency penalties `0.0`, and a
64-token penalty window. These match llama.cpp's built-in sampling defaults,
before any GGUF metadata or application overrides. Explicit request values
win. Min-P accepts `0...1`; zero disables it. Presence and frequency each
accept finite values in `-2...2`. `repeat_last_n: 0` disables all history
penalties; `-1` uses the complete effective history. The window includes
cached and newly prefetched prompt tokens plus generated tokens.

The chain is penalties → Top-K → normalized Top-P → Min-P → temperature.
Penalties act on post-softcap logits: positive seen-token logits are divided
by repetition penalty, nonpositive logits multiplied; then subtract
`count * frequency_penalty + presence_penalty`. Counts are restricted to the
penalty window. Nonzero penalties with an enabled window require the logits
path even at temperature zero.
Top-K accepts `0` (off) or `1...256`; with positive temperature, disabling
Top-K requires `top_p: 1`. Full-vocabulary Min-P remains supported.

### Thinking

`reasoning_effort` accepts `xhigh`, `medium`, `low` and `none`, except on
Muse, which has its own levels below.
`chat_template_kwargs: {"enable_thinking": true}` or `false` is the plain
switch; an explicit effort takes precedence. Each model takes its thinking
controls from the chat template embedded in its file, and an omitted control
leaves that template's own default. Thinking is returned as
`reasoning_content`; preserve that field when replaying history. A request
that asks for thinking without a completion cap defaults to 32,768 tokens,
and any other to 4,096, both subject to available context.

- Gemma R4 uses `reasoning_effort: "none"` for direct answers, as the
  app does by default. `low` and `medium` select the template levels of
  the same name. The API maps `xhigh` to Gemma's `high`. Replay actual
  function calls and their matching `tool_call_id` results in order.
- Swift-Qwen4 uses the checkpoint's own template and the
  [adaptive policy](ENGINE.md#adaptive-text-windows-in-mference). Do not
  assume that a draft head is present or active.
- MiniCPM5 15B reads only the switch, and its template thinks unless that is
  false: omitted controls think, `none` does not, and the other efforts think.
  With thinking off, the model may answer a request that offers tools without
  calling one (seen in the real-model check); leave thinking on for tool use.
- Muse always thinks. It takes `low`, `medium`, `high` and `xhigh`, and an
  omitted effort means `xhigh`. `none` and `enable_thinking: false` are
  rejected. Without a completion cap, every request gets the 32,768-token
  default.

### Limits

The server runs one model at a time and returns one choice. It does not
support the Responses API, legacy Completions, embeddings, multimodal input, structured output,
batching, or log probabilities.

By default (without `--app-gguf`), the server loads a fixed FP16 KV
context capped at the smaller of 32,768 tokens and the model's own maximum.
`--max-context <N>` accepts `1...262144` (clamped to 32,768) and sets an
explicit fixed limit for prompt plus reply; omitting `--max-context` or
passing `--max-context max` keeps the unrequested 32,768 default. For Muse,
an unrequested default fixed FP16 load tries 32,768 tokens and, if live
memory cannot admit it (for example under the 2 GiB cold mapped allowance
on a busy 32 GiB Mac), halves down to 16,384 or 8,192 tokens; requests are
then enforced against that actual allocated window even though
`GET /v1/models` still reports `max_model_len: 32768`. An explicit numeric
`--max-context` (including `--max-context 32768` or `--max-context 8192`)
is never halved: if it does not fit, the load fails with HTTP 503
(`insufficient_memory`). llama.cpp's 256-position padding is charged to
admission and never increases the usable token limit.

For the Mac app’s adaptive memory policy, launch
`MferenceServer --library --app-gguf`. `--app-gguf` cannot be combined with
`--max-context`. `GET /v1/models` still advertises `max_model_len: 32768`,
while the app policy selects the KV format and starting allocation per
model and can grow up to 65,536 tokens for longer text requests (using
`Q8_0` KV for MiniCPM5, Swift-Qwen4, Pico and Muse, and FP16 for Gemma R4).
For Muse, adaptive `Q8_0` keeps all 52 layers at the full padded length
plus 4,259,840 bytes of per-layer F32 rotation matrices, and can start at
32,768 (or a smaller 4,096-aligned window that fits the request) when live
memory cannot admit 65,536. The prompt cache flags still apply. See the
[paired comparison guide](GGUF_BENCHMARKS.md#compare-the-apps-memory-settings).

Each model has its own [memory floor](ENGINE.md#models-and-identifiers). Use one
model process at a time.
