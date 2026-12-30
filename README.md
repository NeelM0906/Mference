<p align="center">
  <a href="https://mference.app/"><img src="site/assets/icon.png" alt="Mference logo" width="120"></a>
</p>

<h1 align="center">Mference</h1>

<p align="center">
  <b>Truly private AI, on your Mac.</b><br>
  Ask a question, draft a reply or make sense of a folder of documents.
  Mference runs the assistant on your Mac. You choose which folders to index,
  which accounts to connect and when to turn on Web.
</p>

<p align="center">
  <b>Mac 0.5.0</b> · Apple silicon, 16 GB or more, macOS 26 or later<br>
  <a href="https://github.com/NeelM0906/Mference/releases/latest/download/Mference.dmg">Download</a> ·
  <a href="#get-started">Get started</a> ·
  <a href="https://github.com/NeelM0906/Mference/releases">All releases</a>
</p>

<p align="center">
  <a href="https://mference.app/"><b>mference.app</b></a>
</p>

<p align="center">
  <img src="site/assets/shots/web.webp" alt="A chat about the Moon cites NASA’s explanation of tidal locking" width="820">
</p>

<p align="center">
  <a href="https://mference.app/assets/film/mference-launch.mp4?v=3"><img src="docs/assets/readme/film-poster.jpg" alt="Mference for Mac, showing the Today screen" width="520"></a><br>
  <a href="https://mference.app/assets/film/mference-launch.mp4?v=3"><b>▶ Watch the 48-second preview</b></a><br>
  <sub>The screenshots and preview use sample data and scripted replies.</sub>
</p>

## What it does

- **Start with Gemma 4 12B.** Mference offers its download on first run:
  Mference R4 and its image encoder. The [other models](#models) are optional.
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
- **Search the web.** Turn on Web in a chat to get answers with numbered
  sources. Mference uses the bundled SearXNG search engine.
- **Calendar and to-dos, in step with your Mac.** Your Mac's calendars in day,
  week, month and year views, to-dos that sync with Reminders once you turn it
  on, and questions about your week answered from your own calendar.
- **Notes** with checklists, headings and attachments, kept on your Mac.
  Dictate into any note, record a meeting with speaker labels and get its
  decisions and action items, or transcribe an audio file. Choose **Ask Notes**
  to select saved passages and review a draft in a private chat. Check the
  numbered sources against the quoted lines or transcript times.
- **Mail** drafts replies in your voice. You review each draft and press Send.
  In 0.5.0, you can also search Apple Mail in chat with your permission.
- **Skills** help you find recurring charges with Unpay, leave newsletters
  with Unsubscribe or check services against a public breach list with Leak
  Check. Unsubscribe contacts only the senders you select and approve.
- **Browser and Connections.** Review a form before submitting it or take
  over the page. Enable individual MCP tools in Settings → Connections.

With Web on, searches can send text from your chat to search engines.
Websites can receive page requests and form entries. Connected services
receive tool inputs. The 0.5.0 download checks outgoing requests for sensitive
details but can miss them. Builds from main don’t run these checks.
[Offline mode](https://mference.app/#privacy/offline) disables these features
and model downloads.

<table>
  <tr>
    <td width="50%"><img src="site/assets/shots/find.webp" alt="Find highlights the security deposit clause in an apartment lease"><br><sub><b>Find</b> · Search your files and preview matches.</sub></td>
    <td width="50%"><img src="site/assets/shots/chat.webp" alt="Two answers about paid time off cite an employee handbook"><br><sub><b>Chat</b> · Ask follow-up questions about your files.</sub></td>
  </tr>
  <tr>
    <td><img src="site/assets/shots/mail.webp" alt="An unsent email reply with controls to change its tone"><br><sub><b>Mail</b> · Draft a reply and edit it before sending.</sub></td>
    <td><img src="site/assets/shots/calendar.webp" alt="A week view with three openings of at least two hours"><br><sub><b>Calendar</b> · Find free time and block it off.</sub></td>
  </tr>
  <tr>
    <td><img src="site/assets/shots/notes.webp" alt="A meeting summary with a decision, tasks and due dates"><br><sub><b>Notes</b> · Turn a meeting recap into to-dos.</sub></td>
    <td><img src="site/assets/shots/scan.webp" alt="A hardware store receipt and editable expense fields"><br><sub><b>Scan</b> · Export receipt details to a spreadsheet.</sub></td>
  </tr>
</table>

## Models

Choose one model per conversation. Switching unloads the current model.
Disk sizes below are decimal and cover the model files. The app and its
local services also need storage and memory.

| Model | Use | Format | Download | Mac memory |
| --- | --- | --- | --- | --- |
| [Pico · 3.7B](https://huggingface.co/LordNeel/K2-Horizon-3.7B-Pareto-GGUF) · K2-Horizon | For everyday tasks on smaller Macs | Pareto Q5_K_M | 3.64 GB | 8 GB or more |
| [Gemma 4 12B](https://huggingface.co/google/gemma-4-12B-it) · Mference R4 | Default for chat, mail, search, files and images | Q4_K_M with F16 image encoder | 7.50 GB, two files | 16 GB or more |
| [MiniCPM5 15B-A2.5B](https://huggingface.co/bartowski/MiniCPM5-15B-A2.5B-GGUF) | Optional text model | Q4_K_M | 9.78 GB | 16 GB or more |
| [Swift-Qwen4 35B-A3B](https://huggingface.co/ukisai/Swift-Qwen4-35B-A3B-GGUF) | Optional text model for larger Macs | IQ2_S, two files | 25.54 GB | 32 GB or more |
| [Alto · 30B](https://huggingface.co/LordNeel/Muse-Glimmer-1.5-30B-Exact-QAD-GGUF) · Muse-Glimmer 1.5 | For coding and complex tasks | Exact-QAD 2.5bpw | 8.93 GB | 32 GB or more |

The 0.5.0 download supports Gemma, MiniCPM5 and Swift-Qwen4.
[Building from main](https://mference.app/#developers/build) adds Pico and Alto.
For Skills, Mail in chat, Browser, MCP connections and outgoing privacy checks,
use the 0.5.0 download.
Look for **Muse** in the app to select Alto.
Available memory and the size of your request also affect [what can run](docs/ENGINE.md#metal-prefill-and-memory-checks).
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
4. To return to a long document in Gemma, MiniCPM5 or Pico, you can enable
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
