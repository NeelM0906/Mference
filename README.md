<p align="center">
  <a href="https://mference.app/"><img src="site/assets/icon.png" alt="Mference logo" width="120"></a>
</p>

<h1 align="center">Mference</h1>

<p align="center">
  <b>Truly private AI, on your Mac.</b><br>
  Ask a question, draft a reply or make sense of a folder of documents.
  Mference runs the assistant on your Mac. You choose which folders to index,
  which accounts to connect and when to send a web query.
</p>

<p align="center">
  <b>Mac 0.4</b> · Apple silicon, 16 GB or more, macOS 26 or later<br>
  <a href="https://github.com/NeelM0906/Mference/releases/latest/download/Mference.dmg">Download</a> ·
  <a href="#get-started">Get started</a> ·
  <a href="https://github.com/NeelM0906/Mference/releases">All releases</a>
</p>

<p align="center">
  <a href="https://mference.app/"><b>mference.app</b></a>
</p>

<p align="center">
  <img src="docs/assets/readme/chat.jpg" alt="Mference answering a question about GTA 6 from the web after five searches, with numbered sources, using Qwen 4 on the Mac" width="820">
</p>

<p align="center">
  <a href="https://mference.app/assets/film/mference-launch.mp4"><img src="docs/assets/readme/film-poster.jpg" alt="Mference for Mac, showing the Today screen" width="520"></a><br>
  <a href="https://mference.app/assets/film/mference-launch.mp4"><b>▶ Watch the 37-second preview</b></a>
</p>

## What it does

- **Start with Gemma 4 12B.** Mference offers its download on first run:
  Mference R4 and its image encoder. The two [other models](#models) are optional.
- **Check an answer against your sources.** Open **File › Ask About Sources…**
  to compare meeting notes with a price table, inspect citations, verify a
  column total and edit an unsent draft. [Try it with local files](docs/SELECTED_SOURCES.md).
- **Chat with your files.** Ask about what's in your files, like a lease, a
  quote or your notes, and the answer comes back with the files it used.
  Attach a CSV or TSV and ask about a code such as RS-408. For unambiguous
  matches, expand the matching rows beside your question to check the
  original cells, including blanks.
- **Find files by what is in them**: "the lease clause about pets", "that
  screenshot with the wifi password", "the zebra photo". Word matches show as
  you type and meaning matches follow, from any app with ⌥Space. Turn on photos,
  video and audio to search what is in them. The index and its small search
  model stay on your Mac.
- **Scan images.** Receipts, documents and screenshots are read on the Mac.
- **Search the web when you need it.** Turn it on for a chat and answers come
  back with numbered sources, through SearXNG, the open-source metasearch
  engine, bundled inside the app. Offline mode turns it off, along with every
  model download.
- **Calendar and to-dos, in step with your Mac.** Your Mac's calendars in day,
  week, month and year views, to-dos that sync with Reminders once you turn it
  on, and questions about your week answered from your own calendar.
- **Notes** with checklists, headings and attachments, kept on your Mac.
  Dictate into any note, record a meeting with speaker labels and get its
  decisions and action items, or transcribe an audio file. Choose **Ask Notes**
  to select saved passages and review a draft in a private chat. Check the
  numbered sources against the quoted lines or transcript times.
- **Mail** reads your Apple Mail mailboxes and drafts replies in your voice.
  You press Send for email drafts. In the 0.5 release candidate you can also
  search mail in a chat and review selected newsletter unsubscribe requests.
- **Skills** in 0.5 include Unsubscribe, Unpay for recurring charges in
  receipts, and Leak Check for comparing services with a public breach list.
  Choose a skill with `/` or `+` in a local model chat, or add a skill folder.
- **Web and connections** in 0.5 include a visible browser and optional MCP
  services in Settings → Connections. Searches, pages and tools can send
  information to other services. Review the destination and contents before
  approving any request. Offline mode disables these network features.

<table>
  <tr>
    <td width="50%"><img src="docs/assets/readme/find.jpg" alt="Find: the search 'the zebra photo' finds two photos by what is in the picture"><br><sub><b>Find</b> matches what is in a picture, not just its name.</sub></td>
    <td width="50%"><img src="docs/assets/readme/files.jpg" alt="Chat answering from a plumber's quote in the person's files: $395 before tax, with each line item"><br><sub><b>Chat from your files</b>: the plumber's quote, itemised.</sub></td>
  </tr>
  <tr>
    <td><img src="docs/assets/readme/mail.jpg" alt="Mail with a reply drafted in the person's voice, not sent until they press Send"><br><sub><b>Mail</b> drafts a reply in your voice. You press Send.</sub></td>
    <td><img src="docs/assets/readme/calendar.jpg" alt="Week view answering 'What does my Thursday look like, and is Saturday evening free?'"><br><sub><b>Calendar</b> answers questions about your week.</sub></td>
  </tr>
  <tr>
    <td><img src="docs/assets/readme/notes.jpg" alt="A meeting recording transcribed into a summary with decisions"><br><sub><b>Notes</b> turns a meeting into decisions and action items.</sub></td>
    <td><img src="docs/assets/readme/scan.jpg" alt="A scanned cafe receipt with merchant, date, total, tax and payment filled in"><br><sub><b>Scan</b> reads a receipt into fields you check.</sub></td>
  </tr>
</table>

## Models

Choose one model per conversation. Switching unloads the current model.
Disk sizes below are decimal and cover the model files. The app and its
local services also need storage and memory.

| Model | Use | Format | Download | Mac memory |
| --- | --- | --- | --- | --- |
| [Gemma 4 12B](https://huggingface.co/google/gemma-4-12B-it) · Mference R4 | Default for chat, mail, search, files and images | Q4_K_M with F16 image encoder | 7.50 GB, two files | 16 GB or more |
| [MiniCPM5 15B-A2.5B](https://huggingface.co/bartowski/MiniCPM5-15B-A2.5B-GGUF) | Optional text model | Q4_K_M | 9.78 GB | 16 GB or more |
| [Swift-Qwen4 35B-A3B](https://huggingface.co/ukisai/Swift-Qwen4-35B-A3B-GGUF) | Optional text model for larger Macs | IQ2_S, two files | 25.54 GB | 32 GB or more |

An 8 GB Mac cannot safely hold any of these configurations in the
[current memory simulation](docs/ENGINE.md#metal-prefill-and-memory-checks).
Available memory and the size of your request also affect what can run.
Earlier chats retain their original model labels. Choosing a replacement
keeps those messages intact. Existing model files stay on disk.

## Get started

1. Open the disk image and drag Mference to Applications.
2. Open Mference and choose **Download Gemma…** (7.5 GB, once). You can look
   around while it downloads. Then ask a question. You need no account.
3. To try a file, choose a folder in Find, let it index, then turn on Files
   in a chat. Ask for the source and check it before relying on a date or
   amount. Web search, Mail, Calendar and speech are optional. Connected
   services may sync data and some features need their own setup.
4. To return to a long document in Gemma or MiniCPM5, you can enable
   **Settings › Chat › Reuse the last long chat after restart**. This saves
   one encrypted checkpoint of up to 8 GiB. Private chats are excluded.
   Turn the option off to clear the checkpoint.

An interrupted download continues in **Settings › Models**. To set up a Mac
without a network, use the offline installer, which carries Gemma. See
[installation and recovery](App/docs/OFFLINE_INSTALLER.md).
Optional models need your approval in **Settings › Models** and use
`~/llm-models/gguf/` by default.

## For developers

For an offline [engine source check](docs/ENGINE.md#check-the-engine-from-a-source-archive),
use Git and Python 3.9 or later. The [model-free Metal checks](docs/ENGINE.md#metal-prefill-and-memory-checks)
exercise the GGUF engine the app and server share through `MferenceEngine`
and llama.cpp.

Build on an Apple silicon Mac with macOS 26 or later, full Xcode and
Swift 6.2 or later. SwiftPM fetches pinned dependencies on the first
build. The app also needs a verified SearXNG runtime. The following
commands prepare a development app with runtime shader compilation.
Set `MFERENCE_METAL_TOOLS` as described in the Metal checks to include
precompiled libraries.

```sh
App/Scripts/searxng/prepare.sh --fetch
swift build -j 4 -c release --package-path App --force-resolved-versions --product MferenceMac
App/Scripts/bundle.sh --no-build
```

Keep the extracted directory intact. The app uses the parent package,
which includes a [patched Jinja snapshot](Vendor/swift-jinja/README.md).
SwiftPM may warn that Swift Transformers also requests `swift-jinja`.
Keep both lockfiles and the local snapshot. If a shell sets
`SWIFTCI_USE_LOCAL_DEPS`, unset it before building so SwiftPM uses the
pinned dependencies instead of looking for sibling checkouts.

After building, run the Mac app tests from the extracted directory with
`Scripts/test.sh -j 4 --package-path App --disable-automatic-resolution`.
They use fake services and need no model files. Running `Scripts/test.sh`
alone tests the root package. The optional disk image fixture needs a Git
checkout because the installer records the source revision.

The checkout contains no weights. The Google link above identifies the
base model. The [offline installer](App/docs/OFFLINE_INSTALLER.md)
requires Mference R4 and its matching projector from an existing verified
installation or [Hugging Face](https://huggingface.co/LordNeel/gemma4-12b-mference-v2-r4-GGUF).

- [Engine API](docs/ENGINE.md)
- [Local OpenAI-compatible server](docs/OPENAI_SERVER.md) and
  [runtime controls](docs/RUNTIME_CONTROLS.md)
- [Compare GGUF engine builds](docs/GGUF_BENCHMARKS.md)
- [CLAUDE.md](CLAUDE.md) for architecture, commands and invariants,
  [CONTRIBUTING.md](CONTRIBUTING.md) before a pull request, and
  [SECURITY.md](SECURITY.md) to report a security issue

## License

Mference is released under the [MIT License](LICENSE). Bundled open
source components are listed in
[Open Source Licenses](OPEN_SOURCE_LICENSES.md).

Model weights retain their own licenses. The offline installer supplies
the [Gemma modification notice](App/Scripts/OfflineInstaller/Gemma.txt)
and the applicable licenses.
