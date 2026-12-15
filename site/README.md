# Mference site

Mference has five static pages with no build step. All assets are served locally.

| File | Role |
| --- | --- |
| `index.html` | Lake scene, workspace tour, app film, model picker and download |
| `features.html` | Entry point for old links. Opens `index.html#features` and retains the text articles for direct section links and visitors without JavaScript. |
| `privacy.html` | What stays on the Mac, how the app uses the network, and what Offline mode stops |
| `models.html` | Supported models, the memory picker, and how to get a model |
| `developers.html` | Build from source, install models, engine, server and CLI |
| `assets/css/lake.css`, `assets/js/lake.js` | Responsive homepage, scroll timeline, controls and film playback |
| `assets/lake/` | Day, dusk and night artwork plus a share preview |
| `assets/film/mference-launch.mp4` | Standalone 37-second app preview linked from the project README |
| `assets/css/site.css` | Light and dark styles for the supporting pages |
| `assets/js/site.js` | Find demo, Offline switch, memory picker and copy buttons |
| `data.js` | Model sizes from the [README](../README.md), and the memory each needs by the app's `MemoryFit` rule |
| `assets/shots/` | App captures made with sample accounts and scripted responses |
| `assets/fonts/` | Geist (OFL, see `OFL.txt`), copied from `App/Resources/Fonts/` |

Run the preview from the repository root.

```bash
python3 -m http.server 8080 --bind 127.0.0.1 --directory site
```

When a size in the README changes, change it in `data.js` and recompute that
model's `need` (install x resident share + headroom, as in
`App/Sources/MferenceAppCore/Models/MemoryFit.swift`).

The tour and the in-page film reuse the same 1920 × 1384 WebP captures.
Keep the full app window visible and preserve the order in `#preview` when
replacing images. Check both the home screen and the file prompt for a
local greeting before publishing. The fixtures use Sam. The MP4 and its
README poster are separate exports.

The homepage advances after 6.5 seconds at rest. Scrolling takes priority and
progression resumes after a short pause. Reduced motion starts with progression
off. The pause button keeps that choice through manual navigation. The closing
scene stays put until the visitor navigates away or chooses Replay.

Before publishing, check the tour and film on desktop and mobile. Try the
feature tabs, question and answer states, model filter, enlarged screenshots,
replay and links on the closing scene. Check that both download buttons
point to the latest release and leave `appcast.xml` to the release process.

## Publishing

`.github/workflows/pages.yml` publishes `site/` to GitHub Pages on every change to
`site/` on `main`. A repository admin sets the Pages source to "GitHub Actions"
once in Settings > Pages.
