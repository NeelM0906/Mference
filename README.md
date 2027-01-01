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
  <b>Mac 0.6.0</b> · Apple silicon, 8 GB or more, macOS 26 or later<br>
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
  <a href="https://mference.app/assets/film/mference-launch.mp4?v=4"><img src="docs/assets/readme/film-poster.jpg" alt="Mference for Mac, showing Today with Pico 3.7B selected" width="520"></a><br>
  <a href="https://mference.app/assets/film/mference-launch.mp4?v=4"><b>▶ Watch the 48-second preview</b></a><br>
  <sub>The screenshots and preview use sample data and scripted replies.</sub>
</p>

## What it does

- **Choose a model for your Mac.** On first launch, Mference offers
  [Pico](#models) on Macs with 8 or 12 GB of memory. On Macs with 16 GB or
  more, it offers Mezzo and its image encoder.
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
  With your permission, chat can also search Apple Mail.
- **Skills** help you find recurring charges with Unpay, leave newsletters
  with Unsubscribe or check services against a public breach list with Leak
  check. Unsubscribe contacts only the senders you select and approve.
- **Browser and Connections.** Review a form before submitting it or take
  over the page. Enable individual MCP tools in Settings → Connections.

With Web on, searches can send text from your chat to search engines.
Websites can receive page requests and form entries. Connected services
receive tool inputs. Mference checks outgoing requests for sensitive details
but can miss them.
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
| [Pico · 3.7B](https://huggingface.co/LordNeel/Mference-Pico-3.7B-GGUF) · K2-Horizon | For everyday tasks on smaller Macs | Pareto Q5_K_M | 3.64 GB | 8 GB or more |
| [Mezzo · 12B](https://huggingface.co/LordNeel/Mference-Mezzo-12B-GGUF) · Gemma 4 | Default for chat, mail, search, files and images | Q4_K_M with F16 image encoder | 7.50 GB, two files | 16 GB or more |
| [MiniCPM5 15B-A2.5B](https://huggingface.co/bartowski/MiniCPM5-15B-A2.5B-GGUF) | Optional text model | Q4_K_M | 9.78 GB | 16 GB or more |
| [Swift-Qwen4 35B-A3B](https://huggingface.co/ukisai/Swift-Qwen4-35B-A3B-GGUF) | Optional text model for larger Macs | IQ2_S with a [Q1_0 table](https://huggingface.co/kineticforge/Particle-Qwen4-35B-A3B-IQ2-Q1-PLE) | 16.90 GB on main | 32 GB or more |
| [Alto · 30B](https://huggingface.co/LordNeel/Mference-Alto-30B-GGUF) · Muse-Glimmer 1.5 | For coding and complex tasks | Exact-QAD 2.5bpw | 8.93 GB | 32 GB or more |

Open **Settings › Models** to see the downloads available for your Mac.
The 0.6.0 release downloads 25.54 GB for Swift-Qwen4. Builds from main use
the smaller table for new downloads and keep existing IQ4_NL installs in place.
The table can affect answers. Check the underlying messages before relying on
a refund status or amount.

Mezzo is the new name for Gemma 4 in Mference. Your chats, model choice and installed files stay in place.
On an 8 GB Mac, memory can be tight with other apps open. Available memory and the
size of your request affect [what can run](docs/ENGINE.md#metal-prefill-and-memory-checks).

## Get started

1. Open the disk image and drag Mference to Applications.
2. Open Mference and choose **Download Pico…** on Macs with less than 16 GB,
   or **Download Mezzo…** on Macs with 16 GB or more. You can look around
   while it downloads. No account is required.
3. To try a file, choose a folder in Find, let it index, then turn on Files
   in a chat. Ask for the source and check it before relying on a date or
   amount. Web search, Mail, Calendar and speech are optional. Connected
   services may sync data and some features need their own setup.
4. To return to a long document in Mezzo or MiniCPM5, you can enable
   **Settings › Chat › Reuse the last long chat after restart**. This saves
   one encrypted checkpoint of up to 8 GiB. Private chats are excluded.
   Turn the option off to clear the checkpoint.

An interrupted download continues in **Settings › Models**.
Optional models need your approval and use `~/llm-models/gguf/` by default.

The separate [offline installer](App/docs/OFFLINE_INSTALLER.md) includes
Mezzo and requires at least 16 GB of memory. On an 8 GB or 12 GB Mac,
use the standard app and download Pico before going offline.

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

The checkout contains no weights. Mezzo is based on
[Google’s Gemma 4 12B IT](https://huggingface.co/google/gemma-4-12B-it).
The [offline installer](App/docs/OFFLINE_INSTALLER.md) requires Mezzo and
its matching image encoder from an existing verified
installation or [Hugging Face](https://huggingface.co/LordNeel/Mference-Mezzo-12B-GGUF).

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
