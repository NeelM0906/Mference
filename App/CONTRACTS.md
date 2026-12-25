# Mference app contracts

## Mac 0.4 beta, December 21, 2026

This section supersedes the earlier model lineup, download policy and
first-run choices recorded below. Existing transcripts and stored
preferences can refer to retired IDs. New requests use only
`AppModel.engineModels`, in this order.

1. Gemma 4 12B · Mference v2 R4 Q4_K_M and its F16 image encoder, under one download approval.
2. MiniCPM5 15B-A2.5B Q4_K_M is an optional text download.
3. Swift-Qwen4 35B-A3B IQ2_S requires both of its GGUF parts.

See [the engine contract](../docs/ENGINE.md#models-and-identifiers) and
[offline installer](docs/OFFLINE_INSTALLER.md). Older native installs,
alternate models, and Apple Foundation Models are excluded from the
default assistant path. Preserve the user's draft when discovery, memory
or integrity prevents a send. The actual tool result determines whether
the assistant may report success for a local action.

## Earlier contracts and ownership (A0)

These files are the contracts the four app teams build against in parallel.
Changing a name, a case, a stored property or a protocol requirement in them
is one PR that the app coordinator approves; the other teams then rebase.
Adding an implementation behind a contract needs no approval.

| Contract | File | Implementation owner |
| --- | --- | --- |
| Package layout and targets | `Package.swift` | U1 |
| Design tokens (color, type, spacing, radius, layout) | `Sources/MferenceDesign/Tokens.swift` | U1 |
| Engine API for the app | `Sources/MferenceAppCore/Engine/EngineServicing.swift` | U2 (`EngineService.swift`) |
| SwiftData schema, store location | `Sources/MferenceAppCore/Persistence/Schema.swift` | U2 |
| Sections in the pill bar | `Sources/MferenceAppCore/Navigation/AppSection.swift` | U1 (shell) |
| Just-in-time permissions | `Sources/MferenceAppCore/Permissions/PermissionBroker.swift` | U2 |
| Chat tool approvals and tool settings | `Sources/MferenceAppCore/Tools/ToolApprovals.swift`, `ToolSettings.swift` | T |
| Speech for Notes (dictation, meetings, files) | `Sources/MferenceAppCore/Speech/SpeechServicing.swift`, `SpeechTypes.swift` | N2 (`SpeechService`) |
| Speech model pins (repo, revision, size, SHA-256 per file) | `Sources/MferenceAppCore/Speech/SpeechModelPins.swift`, `Resources/Speech/SOURCES.md` | coordinator |

Rules that follow from them:

- Views and view models import `MferenceAppCore`, `MferenceDesign` and
  SwiftUI only. Only `MferenceAppCore/Engine` and the composition root
  (`MferenceAppCore/Services/AppServices.swift`) import `MferenceEngine` or
  `Mference`. Among the app's sources only
  `MferenceAppCore/Models/RepackNativeInstaller.swift` imports
  `MferenceRepackCore` (the native model installer), and only the composition
  root builds a `RepackNativeInstaller`; everything else talks to
  `NativeInstallManager`. Tests drive the manager with a scripted
  `NativeInstalling` and check `RepackNativeInstaller`'s options, host guard
  and saved state directly (`NativeInstallTests.swift`), without running an install
  or reaching the network.
- Only `MferenceAppCore/Speech` imports `FluidAudio`, uses AVFoundation
  capture (`AVAudioEngine` input, `AVCaptureDevice`) or creates Core Audio
  process taps; everything else talks to `SpeechServicing`. Tests use
  `FakeSpeechService`: no speech model, microphone, call tap or TCC prompt.
  FluidAudio is used only through APIs that load local, verified folders
  (`AsrModels.loadLocal`, `VadManager(config:vadModel:)`, …); never
  `load(from:)`, `downloadAndLoad` or `ModelHub` (`NetworkAllowlistTests`).
  (The permission broker's existing microphone probe stays in `Permissions`.)
- Only `MferenceAppCore/Updates` imports `Sparkle` (2.10.1, pinned exactly
  in `Package.swift`; App/docs/UPDATES.md). `Scripts/bundle.sh` copies
  `Sparkle.framework` into `Contents/Frameworks` and signs it inside out;
  `Mference --verify-bundle` checks it is there and signed by the app's
  team. No test starts a Sparkle updater or reaches the network.
- Every color, font, spacing and radius in a view comes from
  `MferenceDesign`; no raw hex or point literals in views. Deviation
  (coordinator ruling 2026-11-18): a screen may keep its own layout sizes
  (column widths, panel widths, icon frames) as named constants in a
  per-screen `*Metrics` enum; inside `MferenceDesign`, component sizes are
  named in `MFMetrics`.
- Tests drive the engine through `EngineService` over an `EngineHost` with
  `FakeEngineBackend`; no test loads a model or touches the network.
- Find (2026-11-19) adds `AppSection.find` after Chat, and one exception to
  "one resident model": its search model (EmbeddingGemma 2, text, ~310 MB,
  plus its image and audio encoders, ~555 MB, when Photos, video and audio is
  on) runs through `MferenceEngine.LlamaEmbedder` in `Engine/FindEmbedderLive.swift`,
  a small second llama.cpp context that is never an `EngineHost` model and is
  freed when Find is idle. Find's tests use `HashingTextEmbedder`. Find also
  adds `AppPermission.photos` (`NSPhotoLibraryUsageDescription`), asked only
  when the person turns on Settings › Find › Photos library; the library is
  read through PhotoKit (`Find/FindPhotos.swift`), never as files. Find's
  views also use AppKit for the floating panel, the ⌥Space hot key, open
  panels and Quick Look thumbnails.
- Harness adoption (2026-12-09) adds `SettingsView.Pane.chat` and
  `SettingsView.Pane.tools` after Models (Settings › Chat: the metrics row
  under the composer; Settings › Tools: permission for new chats and per-tool
  Ask, Allow or Off). The shell passes `SettingsView(tools:)` (a
  `ToolSettingsPage` over `ChatViewModel.settingsRegistry()`); without one
  (no chat model, as in snapshots) Tools stays out of the sidebar and the
  page (`SettingsView.hiddenPanes`), and Settings opened at a hidden pane
  starts at Models.
- The composer reads skills through `SkillPickerModel` (2026-12-24:
  `skillChoices`, `skillInUse`, `useSkill(_:)`). "/" opens the menu only while
  it and the start of a name, or of a later word in one, are the whole message. Return, Tab, a click, or
  Space after a whole name picks, and only then is the message emptied.
  Sending never changes the text and never turns a skill on. The live chat has
  no skills yet, so "/" is a character there.
- Rich per-feature values (citations, steps, scan fields) are Codable types
  owned by the feature and stored as `Data` in the schema's `*JSON` fields, so
  a feature can evolve them without a schema migration.

## SwiftData schema V4 (Notes summaries, 2026-12-07)

`MferenceSchemaV4` is V3 plus three optional strings on `NoteRecording`:
`detectedKindRawValue` (the kind a recording's transcript was detected as
when its summary was written: meeting, talk, lecture or memo),
`summaryKindRawValue` (the kind the person picked instead) and
`summaryDigestRawValue` (the SHA-256, in hex, of the summary as Quick last
wrote it: one canonical line per block, with its kind, tick, formatting and
text, without the invisible end line; a kind switch rewrites at once only
while the summary still matches it, and asks first otherwise). The V3 to V4 stage is lightweight;
existing notes open with all three nil. A nil kind means "not detected yet":
their summary stays as written until someone summarizes them again, and
detection never runs on them by itself. A nil digest counts as changed, so a
switch on those notes asks first. A store migrated to V4
cannot be opened by an app built on V3 (0.2.4 and earlier), so this ships in
a batched update. Test: `SchemaV4MigrationTests`.

## SwiftData schema V5 (chat records, 2026-12-09)

`MferenceSchemaV5` is V4 plus one optional attribute on `Conversation`:
`recordJSON` (external storage), the chat runtime's JSON `ChatRecord`, which
holds what the chat's model was shown beyond the stored messages: the system
prompt's sections, notes added to requests, the summary of older messages
and the log of rewrites. It is saved after each answer, so a summary
survives a relaunch and a long chat does not overflow its context until it
is summarized again. The record is owned by the chat runtime and may grow
fields without a migration; a record that does not decode is dropped and
rebuilt from the stored messages, logged as "Restored after relaunch.", as
are chats from before V5 (nil). The V4 to V5 stage is lightweight. A store
migrated to V5 cannot be opened by an app built on V4 (0.2.5 and earlier),
so this ships in a batched update. Test: `SchemaV5MigrationTests`.

`RecordingSummaryState` (stored as its raw value in
`NoteRecording.summaryStateRawValue`) gains `writing`, stored while Quick
writes a summary, instead of `failed`. Found at launch it means the app quit
mid-write: it shows Retry and is never resumed by itself. A raw value a build
doesn't know reads as `none`. No new field and no migration stage. Test:
`SchemaTests/unknownKindsReadAsPlainNotes`.

## Speech: call audio heard (N2, 2026-11-20)

macOS can't report whether call audio (the Core Audio process tap) was
allowed: a refused tap does not fail, it delivers exact silence. So the
permission reads `.granted` once it has been asked, and is never stored or
shown as denied from silence. Two additions to `SpeechServicing` cover the gap:

- `SpeechServicing.hasHeardCallAudio` (read-only, never prompts): whether a
  meeting's tap has ever heard other apps (`SystemAudioPermission`). Settings
  › Speech shows call audio as "System audio recording · asked" until it is
  true, then "· allowed". `FakeSpeechService.setHasHeardCallAudio(_:)` sets it.
- `MeetingEvent.noCallAudioHeard`, a hint sent at most once per meeting.
  It is sent when call audio is on, the tap has delivered only exact silence
  for 30 s of recording, and the tapped apps are playing sound
  (`kAudioProcessPropertyIsRunningOutput`: every app but Mference for All
  apps, else the chosen app). When Core Audio can't say whether they play,
  30 s of silence alone sends it. While they don't play, it is checked again
  every 5 s. The meeting keeps recording both tracks. Show it with
  `MeetingEvent.noCallAudioHeardMessage`: "No call audio yet. If the other
  side is talking, check Call audio in System Settings."
  `FakeSpeechService.MeetingScript(noCallAudioHeard: true)` sends it right
  after `.started` when the meeting records call audio. `MeetingSession`
  keeps it as `callAudioHint` (cleared once the call track carries speech,
  when call audio stops, on dismiss, and when the meeting ends; never written
  into the note), and the meeting screen and the menu bar show it.

## Build and test

The app builds with Xcode's toolchain (SwiftData's `@Model` macro is not in
the Command Line Tools). On the shared machine every build and test goes
through the lock (`scratch/program/lock.sh`, workstreams `app`, `a1`..`a4`):

```bash
swift build -c release --package-path App
swift test --package-path App
```

## Bundle signing (P4, as changed 2026-11-19)

`App/Scripts/bundle.sh` signs `Mference.app` with, in order:
`MFERENCE_SIGN_IDENTITY` when set (`-` forces ad hoc); else the
maintainer's self-signed code-signing identity whose name starts with
**"Mference Local Signing"** (any case, trailing punctuation ignored; used by
its SHA-1), when `security find-identity -p codesigning` lists it; else ad hoc, with a
notice. With the local identity, the designated requirement is
certificate-based, so TCC grants (Full Disk Access, Calendar, Reminders,
Camera) survive rebuilds. With ad hoc it is a cdhash, and every build is a new
app to TCC. The bundle log prints the identity and the designated
requirement. bundle.sh never creates or trusts a certificate: the maintainer
makes that one in Keychain Access. `bundle.sh --copy-to DIR` also publishes
the app to `DIR/Mference.app` with `DIR/COMMIT` (commit, dirty flag, time,
identity), and refuses while a process runs from it.

## Engine: image understanding (Phase 2, 2026-11-24)

`EngineServicing` gains what lets Quick and Deep see pictures:

- `ChatTurn.images: [ChatImage]` (encoded picture bytes) on user turns.
  `EngineService` decodes them for a model whose engine traits say
  `supportsVision` (a GGUF model with its vision projector paired) and drops
  them for every other model. `ConversationStore.turns(for:seesImages:)` sends
  a message's pictures in every later turn too, so prompt reuse holds; the
  text read from them stays in the turn either way.
- `AppModel.supportsImageUnderstanding` (Quick, Deep) and
  `ModelOption.seesImages` / `imageUnderstandingBytes` (the add-on is installed
  and paired).
- The add-on's pins are `DownloadSource.imageUnderstanding`; it downloads
  through its own `DownloadManager` (`AppServices.imageDownloads`) into
  `~/llm-models/gguf`, where the engine pairs it with the model. Quick's is
  saved as `Qwen3.5-4B-mmproj-F16.gguf`. The Model Library shows it as
  "Image understanding" under Quick and Deep (download after approval,
  remove), and the chat offers it once, on the first picture attached to
  Quick or Deep without it (`AppSettings.hasOfferedImageUnderstanding`).
  Until it is installed, pictures reach the model as their OCR text.

Apple's on-device model (2026-11-24): where FoundationModels reports the
`.vision` capability (macOS 27), `AppleModelInfo.seesImages` makes the Apple
row `seesImages`, and `FoundationChatModel` sends a user turn's pictures as
image attachments ahead of its text, in history turns too. Nothing to
download, so the chat never offers image understanding for it.

## AppModel: Bonsai 2.5 27B (2026-11-25)

`AppModel.bonsai27b` (`bonsai-2.5-27b-q2_0`, `EngineProductSlot.bonsai27b`):
PrismML's Ternary Bonsai 2.5 27B, llama.cpp's stock `Q2_0` with its MTP head,
in the "Also on this Mac" group. It follows Deep's rules: offered only on Macs
with more than 16 GB, downloaded after approval
(`DownloadSource.bonsai27b`), and image understanding through its own Q8_0
projector (`DownloadSource.bonsai27bImageUnderstanding`).

## AppModel: picker grouping and Inkling's label (2026-11-27)

The chat's model picker groups its rows by size (Small, Large, Mixture of
experts; the default) or by family, from `ModelPickerGrouping` in
`MferenceAppCore/Models`, and keeps the choice under its `storageKey`.
`ModelGroup` is unchanged: the menu bar still uses it, and
`group == .recommended` now draws a Recommended tag on Quick and Deep inside
their picker section. `AppModel.isPreview` is Maple only, and Inkling 2 Mini's
`detail` is "Looped MoE" (it was "Mini").

## AppModel: MiniCPM5 15B-A2.5B (2026-12-04)

`AppModel.minicpm5_15b` (`minicpm5-15b-a2.5b-q4_k_m`,
`EngineProductSlot.minicpm5_15b`): OpenBMB's MiniCPM5 15B-A2.5B mixture of
experts, bartowski's imatrix Q4_K_M run by llama.cpp (`minicpm5_moe`), in the
"Also on this Mac" group and the picker's Mixture of experts and MiniCPM
sections. No gate of its own: it is fully resident, so `MemoryFit` offers it
where the file and its KV fit (16 GB and up), downloaded from
`DownloadSource.minicpm5_15b`. Text only, no MTP head; the thinking switch
applies (its template reads `enable_thinking`).

## AppModel: Qwen 4 replaces Qwen 3.6 (2026-12-04)

`AppModel.qwen4` (`qwen4-35b-a3b`, `EngineProductSlot.qwen4`): Unsloth's
UD-IQ3_S of Qwen4 35B-A3B, run by llama.cpp with MTP, in the "Also on this
Mac" group and the picker's Mixture of experts and Qwen sections, offered on
Macs with 32 GB or more. `DownloadSource.qwen4` downloads both parts of the
split GGUF (`DownloadSource.parts`): part 2 first, then part 1, the file the
engine lists the model by. `AppModel.qwen36` is removed, with its native
install: a chat or default that named it opens on Quick, and an existing
`qwen36.gturbo` is left on disk, unlisted by the app. The engine and
`MferenceServer --library` still serve the `qwen36` slot.

Every switch over `AppModel` handles `.qwen4` and has no `.qwen36` case;
`AppModel(rawValue: "qwen36")` is `nil`. A picker row for a missing model
that Settings > Models does not offer on this Mac (below its memory floor, or
too large for its memory: `MemoryFit.missingModelReason`) gives the memory
reason; otherwise it says
where the model comes from: "Download it in Settings > Models" for a model in
`DownloadSource.product`, "Install it in Settings > Models" for one in
`NativeInstallSource.product`. With only part 1 of Qwen 4 on disk, the
engine's "incomplete split GGUF" reason reads instead that one of its two
files is missing and to download it in Settings > Models. "Add a model
file" accepts either part of Qwen 4 and saves it under its own name, and
refuses before copying the file of a model this Mac does not offer
(`ModelImportError.notOfferedHere`).

## Engine: per-answer usage in `GenerationSummary` (2026-12-09)

`GenerationSummary` gains four optional counts the engine already reports,
for the chat's metrics row: `cachedPromptTokens` and `reasoningTokens` from
`EngineUsage`, and `draftTokensProposed` / `draftTokensAccepted` from
`EngineTimings`. `EngineService.summary(_:)` maps them; a backend that does
not report one leaves it nil, and the app never estimates it. The new
initializer parameters default to nil, so existing callers are unchanged.
Test: `EngineServiceTests/summaryCarriesTheEnginesUsageAndTimings`.

## Tools: approvals and settings in AppServices (2026-12-09)

`AppServices.toolApprovals` (`ToolApprovals`) holds the chat tools'
questions waiting for the person and their "Allow for this chat" grants, for
the app session. `AppServices.toolSettings` (`ToolSettings`) holds the
permission mode (Read only, Ask first, Allow changes; a default and one per
chat) and each tool's Off, Ask or Allow, saved in the same store as
`AppSettings`. Both are built once by the composition root; tests pass a
`ToolSettings` over an `InMemorySettingsStore`. `PermissionBroker` is
unchanged and stays about macOS privacy permissions: a tool that needs one
asks the broker for it when it runs, apart from the tool's own approval.

What a tool may do and whether it leaves the Mac are separate (2026-12-23).
`ToolEffect` says what it does; `buys` is new and always asks, like `sends`
and `deletes`. `ToolSpec.leavesMac` says a call sends something out, whatever
its effect. Such a tool runs only while the chat's Web switch is on, web search
is on in Settings and the app is not offline. All three are read again right
before each call runs, so switching any of them off stops the next call of an
answer that is still being written, and the refusal names the one that did.
`makeAnswer(mayLeaveMac:)` has no default: each caller says how it reads
Settings and Offline mode. A call that stays on this Mac does not depend on any
of them, also when they change while its card waits.
"Allow for this chat" is stored as a `ToolGrant`: a tool, or a scope the plugin
names in `grantScope(for:)`, such as one site. A scope covers the plugin's
look-ups only, and the card names it. A call that changes something inside a
scope asks every time, except in Allow changes mode (unless its tool is set to
Ask) or when its tool is set to Allow: its card has no "Allow for this chat".
Changing any tool's setting clears every scope. `ToolSpec.mayBeAllowed` false
offers Ask and Off only, and asks in every mode until the person allows it for
the chat.

A question shows every argument of the call when the plugin gives no preview. A
plugin with its own card shows what it chooses, so it must choose what the
person needs to see. What comes from outside the app is one line each
(`ToolPresentation.line`): argument names and values, a scope's name, the title
and the line about the call. A line break shows as "⏎", characters nobody sees
or that change the direction of text are dropped. Argument names and values are
always whole there, and so is the line a plugin writes about the call. Only the
title, a scope's name and the usual line, which repeats the arguments, can be
cut: they keep their start and end around "… 1,234 characters left out …". A
plugin's own preview, and the outgoing text when private text is in it, are
shown as they are.

A card can hold boxes to tick (`ToolPresentation.choices`). The approval then
covers the ticked ones alone: the tool reads them in `ToolRunContext.chosen`,
nothing can be approved with none ticked, and the card has no "Allow for this
chat". The ticks are kept with the waiting question, so the card shows the same
ones when it is drawn again. `chosen` is nil when no card with boxes was
answered, and a tool that offers boxes must then do nothing: offer them only
from a tool whose effect always asks, each with an id of its own. The outgoing
check sees every box; the record asks `outbound(for:chosen:)` and names the
ticked ones.

## What leaves the Mac (2026-12-23)

Every tool whose `ToolSpec.leavesMac` is true says what a call would send, and
where, in `ToolPlugin.outbound(for:)`; a call that cannot is refused.
`ToolPipeline` shows it to an `OutboundChecking` before it asks or runs
anything. The check can clear it, ask, or refuse. It may mark the parts it asks
about; with none marked, the call still asks. It then gets one `OutboundRow` per
call that runs. The row says where the call went and what it sent only when
nothing in it had to be reviewed. Otherwise it holds the
tool, the time, the person's answer and that there was private text; from a
private chat, or one made private while it answers, not even the last. Nothing
is masked: parts of a text always gave the rest away. The marks below exist only
while that check is on, so no recorder ships before it.

An empty search, or a page address that cannot be read, is refused as a wrong
argument before all this, so it leaves no row. Right before a call runs, the
pipeline reads what it sends, and the scope it is allowed for, once more: when
either changed (the page moved to another site, the year did), the call is
refused. A call stopped or refused while its row was being saved keeps the row.

The pipeline also compares the outgoing text with the chat's private text
(`PrivateText`): results of plugins whose `returnsPrivateText` is true,
attachments, memories, Calendar's hidden context and Review in Chat's excerpts.
A copied address, number, name, code or five-word phrase that the person did not
type asks first, whatever the chat allows. A date is no number. It misses text that was reworded,
translated, encoded or split over several calls. This stays off in the shipped
app until `OpenAgentFeatures.asksBeforePrivateTextLeaves` is turned on.

One approval covers a part to the same receiver for the rest of that answer
(2026-12-24), until the person says no to a card for that receiver. It never
covers a connection or a tool that sends or changes something. A plugin whose tools
read in places (a site) says in `ToolOutcome.readAt` where the text was really
read, by the name its calls use as their destination. That text may go back
there without a question. It is private everywhere else, and everywhere when the
tool does not say, or once the answer has ended. The names of attached files are
private text too.

The row of a call with private text keeps nothing of it, whether or not it
asked, and neither does one whose receiver is a site with a private name. Each
page a call opens by itself gets a row under the same rules: the results a
search reads, and what a tool reports with `ToolRunContext.opened`. When only the
page's own text stands in its address, the row names the site alone. A
plugin can leave out the row of a call that only looks around
(`isRecorded(_:)`), but not when the person was asked or private text goes
somewhere new.

Tools that read what others wrote without asking (mail, pages, connections) set
`ToolPlugin.needsPrivateTextCheck`. A chat leaves such a plugin out, in answers
and in Settings, while it does not look for private text, and `ToolPipeline`
refuses its calls then, whoever registered it.

The card names the receiver and says that a yes counts for the same details
there until the answer is done. When a tool that reads private text is stopped
without a result, the pages it reported wait for that result before they are
recorded. The file name that Find's "Ask about this" puts in a message is
private text, not the person's words.

## Mail in chats (2026-12-24)

`MailToolsPlugin` (id `mail-tools`, area `mail`) finds and reads Apple Mail in a
chat. It is off in the shipped app until `OpenAgentFeatures.mailTools` is turned
on, together with `asksBeforePrivateTextLeaves`: it sets
`needsPrivateTextCheck`, so it does nothing without that check. The app then
offers exactly `find_mail` and `read_mail`. Any other tool of the plugin needs
`OpenAgentFeatures.mailErrands` as well.

Both tools start as Ask. One "Allow for this chat" covers both.

`AppleServices.mailTools` is the one instance, with a mail source of its own, as
`AppleMailSource` remembers what the Mail screen read last. Previews, tests and
evals get in-memory mail: never make an `AppleMailSource` in `changeTools`.
Nothing is read when the app or an answer starts. The first mail call of an
answer opens the store and, if macOS blocks it, asks for Full Disk Access
through `MailToolsAccess`, once per answer. After the person went to that pane,
the step offers "Reopen Mference" while Mail still cannot be read. What
`AppPermission.fullDiskAccess` says changes with `mailTools`: mail then no
longer simply stays on this Mac.

## Tools a chat asks for (2026-12-23)

A `ToolPlugin` with an `area` (`ToolArea`: an id and one line saying what it is
for) is not listed in every chat. The model reads the lines of the areas the
chat could use in the built-in `find_tools`, asks for one, and the next request
of the same answer lists its tools with their own schemas. The session's
instructions come with them. `openingTool` names the one tool of an area that
is always listed; a call to it that works brings in the rest. When the rest
cannot come, or another area left to make room, its result says so. A plugin
without an area, as all shipped ones are, is always listed, and with no area to
offer there is no `find_tools`: every request is what it was. The order is
fixed: plugins without an area, opening tools, `find_tools`, then areas in the
order they joined. Permissions, Web, Offline mode, grants and the outgoing check
do not know about areas.

The areas in use are `ChatRecord.toolAreas`, saved with the chat by the message
each change followed: an answer written again, or any other rewind, starts with
the areas the chat had there. An area with nothing to list now (its plugin is
gone, Web is off) keeps its place there and is ignored. Added tools together
take at most 2,500 estimated tokens (`ToolAreaList.limit`, definitions only, so
keep an area's instructions short). Over that the least recently used area
leaves, but never one asked for or called in the current answer; when that
leaves no room, `find_tools` says so. An area over the limit by itself is never
offered: only its opening tool is listed.

A plugin whose calls act on something each chat has open gives a plugin for one
answer in `forAnswer(_:)`, with the same id, tools, revision and area. Only its
`grantScope`, `outbound` and `approvalPresentation` may read what is open, and the
`outbound` of a look-up that leaves the Mac says all its card says. The session
compares `ToolRunContext.scope` with what is open at the moment it acts.
`ToolSessionContext.isPrivateChat` says whether the chat is private as the answer
starts. `ToolSpec.runsInReadOnly` false keeps a look-up that acts on what it looks
at out of Read only chats: listed, and refused like a change.

`ChatViewModel(livePlugins:)` reads plugins that come and go (skills,
connections) for each answer. Its owner calls `pluginsChanged()` after a change,
and gets back what no chat can be offered and why (`ToolLeftOut`): a plugin whose
id is taken, a tool whose name is, and an area over the limit. A plugin keeps
its tools whose names are free. The app's own names are always taken, Web's and
Files' also while those are off. An answer keeps the list it started with; a
call whose plugin has gone or changed since is refused, also when that happened
while its card waited.
`ToolPlugin.revision` changes when the same tools would act on something else,
such as another account. "Allow for this chat" is kept for a `LiveTool` (plugin,
revision and the tool as it was), so it never covers another plugin or a changed
one. A scope covers any of the plugin's look-ups, so it is kept for the whole
`LivePlugin` and ends when one of its tools changes or joins, also in the middle
of an answer: the next look asks again. Saved settings go by tool name, so a
connection's tool names carry its own name. `makeSession` runs for every answer
and context estimate, areas included, so it must not connect or load anything.

`ToolOutcome.madeProgress` lets a tool say whether a call moved the work on.
Nil, the default, leaves it to new sources, pages and files, and to new results
of the app's own Calendar, Notes and Mail tools. A live tool must set it: after
three rounds in a row without progress, tool use ends. The repeat reminder
counts identical calls whatever they say. Test: `ToolAreaTests`,
`ToolAreaChatTests`.

### A chat's tool limit (2026-12-24)

While a chat uses a skill, `ToolLimit` leaves it only the tools the skill names,
or, when it names none, those that only look. `ChatViewModel(limits:)` takes a
`ChatLimiting`, which says which limit a chat has. A limit only takes tools away:
the permission, Settings, Web, Offline mode, grants and the outgoing check decide
about the rest as before. It is read again for every request and right before
every call, so it also holds for tools `find_tools` added and for a call whose
card was just answered. Tools it names are listed at once, whatever their area.
Another limit takes the first one's place, never the sum of both. An answer that
had a limit keeps one until it ends, also when the person turned the skill off
meanwhile. The next answer reads the chat's limit anew. Nothing of it stays in the
chat's permission.

### Skills in the app (2026-12-24)

`OpenAgentFeatures.skills` offers skills. While it is off `AppServices.skills` is
nil: no folder is read, nothing is saved, and `ScreenModels.skills` and
`.skillLibrary` are nil too. There is one `SkillLibrary` per app, made in `live()`.
Previews have none, and tests give theirs a temporary folder. `AppRuntime` gives
the chat its plugin and its limits, and the library the chat's tools.

`AppSection.skills` stands last in the sidebar and in `ShellModel.sections`
(Command-9), so no other shortcut moves. Every list of sections goes through
`AppSection.offered(_:)`, which leaves it out while skills are off. A selection
that names it then opens Chat.

The composer reads skills through `SkillPickerModel`, and offers only those that
are on. A chat that follows a skill keeps the tools the skill lists for a plain
question as well. Test: `SkillsInAppTests`.

## App Lock (2026-12-24)

`AppServices.appLock` (`AppLock`) is the one lock of the app. It hides Mference
until the person unlocks it with Touch ID or the Mac password: at launch, when
its window was closed, after a chosen time without use, and at once with "Lock
Now". It encrypts nothing. It is off by default, and always open while
`OpenAgentFeatures.appLock` is off: then no saved setting for it is read, nothing
watches for use, and Settings › Privacy does not show it.

Every way into the app asks `isLocked` before it shows or takes anything. A
window puts its content in `AppLockGate`. A window that is not the main one is
also hidden, and shown again, in `AppRuntime.hideForLock()`, the only owner of
`AppLock.onLock`. A new menu command, service or shortcut rests while locked. The
menu bar items offer Open and Quit, and the one of a recording also Stop.

Use is a click, a key or scrolling in one of the app's windows, and a dictated
phrase (`AppRuntime.watchUse()`). The click or key that finds the idle time over
does nothing else.

Locking removes the windows' content: sheets and file panels close, text typed in
a sheet is lost, and a dictation ends with its last phrase saved. Answers,
downloads, file transcriptions and a recording meeting go on. The next question
of an answer (`ToolApprovals`) and the reason for a macOS permission wait for
`waitUntilUnlocked()`; Stop ends the wait. Tests: `AppLockTests`,
`AppLockServicesTests`, `AppLockWiringTests`, `LockViewTests`.

## Usage counts outside the SwiftData store (2026-12-10)

Settings › Usage reads `UsageLog`. It is an append-only file of
numbers-only rows, kept as JSON lines in
`Application Support/Mference/Usage.jsonl`. A row is the date, the model's
engine id, the chat id, the kind (answer or summary) and token counts and
timings. It never holds message text. The file is not part of the SwiftData
schema, so it needs no migration. Rows older than 90 days fold into one
total per day, model and kind at launch. `ChatViewModel` appends one row per
finished answer, and `ChatRunnerHost.summaryRequestFinished` adds one for
each Summarize now. `AnswerStats.reasoningTokens` carries the thinking
count. `AppRuntime` owns the log. Tests pass none, and the UI harness keeps one in memory.
Lines this build cannot read, such as a retired model's, are kept as they are.
