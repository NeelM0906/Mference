# Mference site

Mference is a static site with one shared lake scene and no build step. All assets are served locally.

| File | Role |
| --- | --- |
| `index.html` | Product tour, film, model picker, Privacy and Developers guides |
| `features.html`, `models.html`, `privacy.html`, `developers.html` | Compatibility links handled by `assets/js/redirect.js` |
| `assets/css/lake.css`, `assets/js/lake.js` | Responsive homepage, scroll timeline, controls and film playback |
| `assets/lake/` | Day, dusk and night artwork plus a share preview |
| `assets/film/mference-launch.mp4` | Standalone 37-second app preview linked from the project README |
| `assets/css/guides.css` | Reading layout, transitions, terminal and offline demo |
| `assets/js/site.js` | Offline switch and copy buttons |
| `data.js` | The app's models: download sizes from the [README](../README.md) and the Mac memory each one asks for |
| `assets/shots/` | Native Mac window captures with public project documents and no connected accounts |
| `assets/fonts/` | Geist (OFL, see `OFL.txt`), copied from `App/Resources/Fonts/` |

Run the preview from the repository root.

```bash
python3 -m http.server 8080 --bind 127.0.0.1 --directory site
```

When a model or size in the README changes, change it in `data.js`. `minRam` is
the memory floor in `EngineProductSlot.minimumPhysicalMemory`
(`Sources/MferenceEngine/EngineTypes.swift`). Raise the `?v=` numbers in
`index.html` when `data.js` or a script changes.

The six feature tabs reuse full-window WebP captures from the Mac app. The film
adds a seventh view of Notes. These captures come from an isolated debug build
of the Mac sources at `7447582f` with in-memory stores, no models loaded, no
account connections and the local name omitted from the greeting. Find uses
word search for “chat” in text exports of the five public release notes in
`App/ReleaseNotes/`. The same text is open in Notes. Today comes from the UI
harness at 0.4.0 with its scripted model and no local name.
Mail shows excerpts from six real [IETF announcements](https://mailarchive.ietf.org/arch/browse/ietf-announce/),
including the [DAWN meeting notice](https://mailarchive.ietf.org/arch/msg/ietf-announce/QhDdZd6z0aiaOFWS55p5qIIOaNw/).
Calendar shows 23 selected sessions from the [IETF 124 agenda](https://datatracker.ietf.org/meeting/124/agenda.ics)
for November 3–7, 2025. The capture build read those public records from memory.
These screenshots do not test Apple account sync, drafting or event creation.

Keep the window visible in full and preserve the order in `#preview`. Check for
personal names, local paths and private content before publishing. Export the
standalone MP4 and README poster from the same film when captures change.

The homepage advances after 6.5 seconds at rest. Scrolling takes priority and
progression resumes after a short pause. Reduced motion starts with progression
off. Space toggles automatic scrolling and Escape pauses it. The closing
scene stays put until the visitor navigates away or chooses Replay.

Use `#privacy` and `#developers` to open the guides, or link to a section such
as `#privacy/offline` or `#developers/build`. Opening a guide pauses the tour
while the lake animation continues. Verify Back, Forward and the close
button from both the opening and closing scenes.

Before publishing, check the tour and film on desktop and mobile. Try the
feature tabs, Find in the privacy guide, model filter, enlarged screenshots,
replay and links on the closing scene. Check that both download buttons
point to the latest release and leave `appcast.xml` to the release process.

## Publishing

`.github/workflows/pages.yml` publishes `site/` to GitHub Pages on every change to
`site/` on `main`. A repository admin sets the Pages source to "GitHub Actions"
once in Settings > Pages.
