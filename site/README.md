# Mference site

Mference is a static site with one shared lake scene and no build step. All assets are served locally.

| File | Role |
| --- | --- |
| `index.html` | Product tour, film, model picker, Privacy and Developers guides |
| `features.html`, `models.html`, `privacy.html`, `developers.html` | Compatibility links handled by `assets/js/redirect.js` |
| `assets/css/lake.css`, `assets/js/lake.js` | Responsive homepage, scroll timeline, controls and film playback |
| `assets/lake/` | Day, dusk and night artwork plus a share preview |
| `assets/film/mference-launch.mp4` | Standalone 48-second app preview linked from the project README |
| `assets/css/guides.css` | Reading layout, transitions, terminal and offline demo |
| `assets/js/site.js` | Offline switch and copy buttons |
| `data.js` | Model names, download sizes, memory floors and release availability |
| `assets/shots/` | Full Mac window captures from the app’s isolated UI harness |
| `assets/fonts/` | Geist (OFL, see `OFL.txt`), copied from `App/Resources/Fonts/` |

Run the preview from the repository root.

```bash
python3 -m http.server 8080 --bind 127.0.0.1 --directory site
```

## Models

Check the latest download against the release tag before editing the picker.
Version 0.6.0 offers Pico from 8 GB, Mezzo and MiniCPM5 from 16 GB, and
Alto and Swift-Qwen4 from 32 GB. Link directly to `#models/pico`,
`#models/mezzo`, `#models/minicpm15b`, `#models/alto`, `#models/swiftqwen4`
or a memory size like `#models/16`. Older Gemma and Muse links still work.

In `data.js`, `disk` counts decimal GB across all files in
[ProductWeights.swift](../Sources/MferenceEngine/ProductWeights.swift).
`minRam` follows `EngineProductSlot.minimumPhysicalMemory` in
[EngineTypes.swift](../Sources/MferenceEngine/EngineTypes.swift). Update
the asset versions in the HTML when changing scripts, styles or images.

## Screenshots and film

The 16 images in `#preview` supply the tour and film in display order.
Each image has a feature name, a one-sentence caption and alternative text
describing the example. Each name matches an illustration in `#draw`.
The guides reuse Find and add ten more views, for 26 captures in all.
A direct link like `#features/notes` opens the corresponding feature.

The 2688 × 1712 captures use isolated debug builds of the Mac app.
The tour, guides and film show 0.6.0 (`585dccbf`), except for Browser and
Calendar, which use the 0.5.0 captures (`bf7df164`). Today shows Pico with
8 GB of simulated memory. The model library shows all five choices at 32 GB.

The [UI harness](../App/Scripts/ui-harness.sh) used in-memory stores,
sample documents and scripted replies. The examples use the bundled
skills, the Settings sheet with preview connections and a local fictional booking
page. The web answer cites
[NASA’s tidal locking page](https://science.nasa.gov/moon/tidal-locking/).
No real account, model, microphone, web search or external tool was used.
Capture inputs omit the local user’s name and unreleased Settings rows.

Keep the full window and check for private details. Export sRGB WebP at
quality 93 for windows with scenic artwork and lossless WebP for the rest.
Match `--window-ratio` to the capture size. When the shots or captions
change, export the 48-second film with its controls hidden at 1920 × 1200,
24 fps, H.264, without audio. Use the first frame for
[`film-poster.jpg`](../docs/assets/readme/film-poster.jpg).

## Checks

The homepage advances after 6.5 seconds at rest. Scrolling takes priority and
progression resumes after a short pause. Reduced motion starts with progression
off. Space toggles automatic scrolling and Escape pauses it. Tabbing to the
opening links, feature tabs, screenshot or model picker pauses the tour.
Keyboard focus follows the playback controls from Pause to Replay. The closing
scene stays put until the visitor navigates away or chooses Replay.

Use `#privacy` and `#developers` to open the guides, or link to a section such
as `#privacy/offline` or `#developers/build`. Opening a guide pauses the tour
while the lake animation continues. Check the close button from both the
opening and closing scenes.

To test Back and Forward in a browser, serve the repository root locally
with `python3 -m http.server 8081 --bind 127.0.0.1` and open
[`Scripts/tests/site_navigation.html`](http://127.0.0.1:8081/Scripts/tests/site_navigation.html).
The test checks keyboard focus, autoplay and scroll restoration, including
two visits to Privacy at different scroll positions.

Run `python3 -B Scripts/tests/test_site.py` from the repository root.
Before publishing, check the tour and film on desktop and mobile. Try the
feature tabs, Find in the privacy guide, model filter, enlarged screenshots,
replay and links on the closing scene. Check that all three download links
point to the latest release and leave `appcast.xml` to the release process.

## Publishing

`.github/workflows/pages.yml` publishes `site/` to GitHub Pages on every change to
`site/` on `main`. A repository admin sets the Pages source to "GitHub Actions"
once in Settings > Pages.
