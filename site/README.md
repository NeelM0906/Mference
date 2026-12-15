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
| `assets/js/site.js` | Sample search, offline switch and copy buttons |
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

Use `#privacy` and `#developers` to open the guides, or link to a section such
as `#privacy/offline` or `#developers/build`. Opening a guide pauses the tour
while the lake animation continues. Verify Back, Forward and the close
button from both the opening and closing scenes.

Before publishing, check the tour and film on desktop and mobile. Try the
feature tabs, question and answer states, model filter, enlarged screenshots,
replay and links on the closing scene. Check that both download buttons
point to the latest release and leave `appcast.xml` to the release process.

## Publishing

`.github/workflows/pages.yml` publishes `site/` to GitHub Pages on every change to
`site/` on `main`. A repository admin sets the Pages source to "GitHub Actions"
once in Settings > Pages.
