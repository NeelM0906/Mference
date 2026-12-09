# UI harness

The real Mac app UI over fake services, for driving the screens by hand or
with computer use without loading a model. Debug builds only: release builds
contain neither the switch nor the fakes, and `Scripts/bundle.sh` refuses a
release executable that names `MFERENCE_UI_HARNESS` or `UIHarness`
(`Scripts/check-no-ui-harness.sh`, which also fails when it cannot read the
executable).

```bash
App/Scripts/ui-harness.sh                                  # default fixture
App/Scripts/ui-harness.sh App/Fixtures/UIHarness/empty     # empty Mail, Calendar, Notes, Find
App/Scripts/ui-harness.sh --no-build -- -shell.appearance dark
App/Scripts/ui-harness.sh --quit
```

The script builds `MferenceMac` in debug through `lock.sh build --` (where
the machine has its own build queue, build `swift build -j 4 --package-path
App --product MferenceMac` through it and pass `--no-build`),
assembles `App/build/ui-harness/Mference Harness.app` (bundle ID
`ai.mference.app.uiharness` in every checkout, so computer use needs one
grant; ad hoc signed, no entitlements) and launches it
with `MFERENCE_UI_HARNESS=<fixture dir>` and its home, `HOME` and `TMPDIR` in
`App/build/ui-harness/home`. The shell's preferences (appearance, first run)
go to the checkout's own defaults suite,
`ai.mference.app.uiharness.<short hash of the App/ path>`
(`MFERENCE_UI_HARNESS_DEFAULTS`; `--defaults-suite` prints it): cfprefsd keeps
defaults in the real `~/Library/Preferences` whatever the home is, so the
suite keeps two worktrees' harnesses apart. The bundle's Info.plist carries the same
environment (`LSEnvironment`), so opening it from Finder or with `open` is a
harness launch too, and a debug build under the harness bundle ID that starts
without the variable stops instead of opening the real services. The reverse
holds as well: harness mode runs only in a harness bundle (not a bare
`swift run`), and the script refuses a debug build that does not carry the
harness (a stale build with `--no-build`). The home and the checkout's defaults suite are
wiped at each launch (`--keep-home` keeps them). It never opens
`/Applications/Mference.app` or the owner's data. Quit from the app's menu
(Mference Harness > Quit Mference Harness) or with `--quit`, which stops only
this checkout's harness app, never another worktree's (every checkout's
harness has the same bundle ID, so computer use cannot tell two apart; a
launch names any other one running); the log is
`App/build/ui-harness/harness.log`. Arguments after `--` go to the app, so
`-shell.appearance dark` (or `light`) sets the appearance, and the app's
diagnostic `MFERENCE_CAPTURE_SECTION=notes` opens on a section.

In harness mode the engine is a `ScriptedEngineService` answering from
`chat.json`; stores and settings are in memory (each launch starts from the
fixture); Find indexes the fixture's folder in memory with the hashing
embedder; Mail, Calendar and speech are the in-memory fakes; downloads allow
no host and installs fail at once; permissions are a `FakePermissionBroker`
that never asks for a privacy permission. The harness takes no system-wide
shortcut (Find's ⌥Space stays the real app's). Launched from a shell, macOS may
attribute the app's file access to the terminal, so the terminal's own grants
apply; the harness itself reads only the fixture and its home. A fixture file
that does not decode, a fixture value out of range, and a variable that is set
but empty each stop the launch with the reason; the app never falls back to
the real services. Keys a file does not know are ignored.

## Fixture directory

Every file is optional. `App/Fixtures/UIHarness/default` uses all of them.

### `harness.json`

| Key | Default | Meaning |
| --- | --- | --- |
| `models` | every model ready | `[{"model": "quick", "state": "ready" \| "notInstalled", "reason": "...", "loadError": "...", "loadSeconds": 30}]`. Models left out are not installed. `loadError` makes the load, and any generation, fail with that message (an install that is there but broken); `loadSeconds` makes a chat on that model load it first for that long, with the engine status `loading` meanwhile (the chat's load card). `model` is an `AppModel` raw value: `quick`, `deep`, `bonsai27b`, `inkling2Mini`, `qwen4`, `minicpm5_15b`, `minicpm5`, `minicpm5_1b`, `maple`. |
| `defaultModel` | Settings' default | The model new chats use. |
| `calendar` | `filled` | `filled` (a week of sample events around today), `empty`, or `noAccess`. |
| `mail` | `filled` | `filled` (six sample messages, two with bodies), `empty`, `needsFullDiskAccess`, or `notSetUp` (no account in the Mail app). |
| `firstRunDone` | `true` | `false` shows first run at launch. |
| `webSearchEnabled` | `true` | Settings > Privacy > Web search. |
| `findFolder` | none (Find off) | A folder inside the fixture for Find to index; a path that leaves the fixture is an error. |
| `physicalMemoryGB` | 64 | The memory the install manager's fit check assumes, 1 to 4096. |

### `chat.json`: scripted replies

```json
{
  "tokenDelayMs": 30,
  "chunkCharacters": 4,
  "rules": [
    {"match": "hello", "thinking": "...", "reply": "Hello!"},
    {"match": "pto", "rounds": [
      {"toolCalls": [{"name": "search_files", "arguments": {"query": "paid time off"}}]},
      {"reply": "You get 25 days."}
    ]},
    {"match": "error", "reply": "Starts, then", "error": {"kind": "generationFailed", "message": "stopped"}}
  ],
  "fallback": {"reply": "Default reply."}
}
```

- A rule answers when the **last user message** contains `match` as whole
  words (case- and accent-insensitive: `pto` matches "PTO?" but not
  "laptop"; a `match` that starts or ends with punctuation, like `[00:00]`,
  needs no word break there; `"*"` matches anything). The first matching rule
  wins.
- `rounds[n]` answers the n-th generation since that user message, so a tool
  round (`toolCalls`) is followed by the next round once the app has run the
  tool. A rule without `rounds` is one round written inline. Past the last
  round, the last round repeats unless it calls tools; then `fallback`
  answers.
- A round has any of `reply`, `thinking`, `toolCalls`, `error`, and may set
  its own `tokenDelayMs` and `chunkCharacters`. The reply streams in chunks of
  `chunkCharacters`, one every `tokenDelayMs`.
- `toolCalls[].name` is a tool the app offers: `search_files` (Find, with
  Files on), `web_search` and `open_page` (with Web on). A round calling a
  tool the request does not offer is skipped, as a model would never call
  it: with Files off, a `pto` rule's search round is passed over and its
  answer comes first. A rule left with no round answers with `fallback`.
- A rule may list `tools` (`"tools": ["web_search"]`): it then matches only
  when the request offers all of them. Rounds count from the last user
  message, so a re-ask of the same message ("Search the web for this", "Turn
  on Files and ask again") starts at round 0 again; give the re-ask its own
  rule with `tools`, ahead of the plain rule for the first ask.
- `error.kind` is an `EngineServiceError` case: `generationFailed`,
  `loadFailed`, `busy`, `requestTooLarge`, `invalidRequest`, `modelUnloaded`,
  `engineUnavailable`, `shuttingDown`; `message` fills the cases that take one.
  The reply, if any, streams first.
- Every engine caller goes through these rules, not only chat: Notes'
  summaries, mail drafts, titles. A Notes summary is parsed in its
  recording kind's shape (meeting, talk, lecture, memo), so a summary rule
  answers that shape and comes ahead of the rules a transcript's words could
  match. The default fixture matches the talk's first line, then a
  transcript's first line, `[00:00]`, for the meeting.

### `web.json`: the fake web

```json
{
  "delayMs": 700,
  "searches": [{"match": "lisbon", "results": [{"title": "...", "url": "https://...", "snippet": "..."}]}],
  "pages": [{"url": "https://...", "title": "...", "text": "..."}]
}
```

`web_search` answers with the first search whose `match` the query contains
(a plain case-insensitive substring, unlike `chat.json`'s whole words);
`open_page` with the page of that exact URL, or a failed step. Each call
waits `delayMs` so the step's progress shows: like the real web tools, it
reports "Searching the web" or "Reading" when it starts and the finished step
after the delay, and a page it opens counts as read (the "Read N pages"
strip under the answer). Answer now or Stop during the delay ends the call at
once with no step, as with the real tools. Nothing reaches the network:
the harness gives chat its own web toolbox and never starts SearXNG.

### `recordings.json`: Notes

```json
{
  "notes": [{"title": "Weekly groceries", "paragraphs": ["Oat milk, eggs"], "minutesAgo": 300}],
  "recordings": [{
    "title": "Product sync", "kind": "meeting", "minutesAgo": 90,
    "sourceFileName": "talk.m4a", "languageCode": "en",
    "speakers": [{"id": "priya", "name": "Priya"}],
    "segments": [{"speaker": "priya", "start": 0, "end": 8, "text": "Let's start."}],
    "summary": {"kind": "meeting", "overview": "...", "decisions": ["..."], "actionItems": [{"text": "...", "owner": "Leo", "due": "Friday"}]}
  }]
}
```

`kind` is `meeting` or `file` (a transcribed audio file; give it
`sourceFileName`). Every segment's `speaker` must be one of `speakers`.
`summary` writes the summary sections in its `kind`'s shape (`meeting`:
`overview`, `decisions`, `actionItems`; `talk` or `lecture`: `overview`,
`keyIdeas`, `takeaway`, `quotes`; `memo`: `summary`, `actionItems`; every key
optional, `kind` defaults to `meeting`); without it the note
is unsummarized. No audio is kept.

## Default fixture

- Models: Quick, Deep, Bonsai, MiniCPM5 2B and 1B ready; Maple installed but
  fails to load; Inkling 2 Mini and Qwen 4 not installed (one with a memory
  reason).
- Chat rules: Notes' summary JSON (the talk's first line, then `[00:00]` for
  the meeting), `hello` (thinking + reply), `stream` (slow Markdown), `think`
  (long thinking), `pto` and `lease` (a `search_files` round), `lisbon` (with
  Web on, `web_search`, `open_page` and a cited answer; without, a reply
  asking for Web), `error` (partial reply, then an error), and `busy`.
- Find (`Documents/`): an employee handbook with a PTO passage, a lease, a
  short trip list.
- Notes: a three-speaker meeting with a written summary, a single-speaker talk
  transcribed from a file (no summary; Summarise writes it as a talk), two typed notes.
- Mail and Calendar filled.

## Models and first-run fixture

`App/Fixtures/UIHarness/models-firstrun`: first run at launch; Quick, Qwen 4
(loads for 30 s), MiniCPM5 15B and Bonsai (loads for 20 s) installed; Maple
found but unusable (moved after install); Mail with no account; Calendar not
asked yet. Every chat gets one short fallback reply.
