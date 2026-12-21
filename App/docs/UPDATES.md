# App updates (Sparkle 2)

How the Mac app updates itself, and how a release feeds it. The release
script's own header (`App/Scripts/release.sh --help`) is the step-by-step
reference. See the [offline installer guide](OFFLINE_INSTALLER.md) for the
single download that includes Gemma and its image projector.

## 1. Signing and the bundle

- Sparkle is pinned to an exact 2.x version in `App/Package.swift` (a
  contract change, its own PR; see [App/CONTRACTS.md](../CONTRACTS.md)).
- `App/Scripts/bundle.sh` copies `Sparkle.framework` into
  `Contents/Frameworks` with its symlinks, drops `Downloader.xpc` (only
  sandboxed apps use it), and signs inside out: `Installer.xpc`, `Autoupdate`
  and `Updater.app`, then the framework, then the app. Never `--deep`. Under
  `--developer-id` every signature gets the hardened runtime and a secure
  timestamp. It adds the `@executable_path/../Frameworks` rpath the SwiftPM
  executable lacks, and `--verify-bundle` checks the framework is there and
  signed.
- Only `--developer-id` builds keep `SUFeedURL`. A build from source has no
  feed, so it never updates itself; Settings › Updates says so.

### Preserving Mail access across Mference updates

For a local Mference update, quit the installed app and run
`App/Scripts/bundle.sh --developer-id --copy-to /Applications`. The release
build and the standalone installer check the Mference bundle ID
(`ai.mference.app`) and Developer ID team (`WJG99LR2KK`). Both install paths
check the incoming app against the installed app's designated requirement
before replacing it. This lets the team renew its signing certificate.

This repository builds **Mference**, the free Mac app. Local development
builds keep the Mference name and use `ai.mference.app.dev` for separate
defaults and privacy permissions. They can still use the same files in
Application Support. Use the UI harness for isolated data.

If an older installation already has a stale Full Disk Access entry, quit
Mference. In System Settings › Privacy & Security › Full Disk Access, remove
the old Mference entry and add the signed app from Applications. Reopen it
and check Inbox. A normal signed update needs no permission reset.

## 2. Sparkle in the app

- **Ownership.** `AppServices.live` builds one `UpdateService`
  (`MferenceAppCore/Updates/`), which drives Sparkle through
  `SparkleUpdaterDriver`. Only that driver imports Sparkle. Views see
  `UpdateServicing`; tests use `FakeUpdaterDriver`, and previews use
  `UnavailableUpdaterDriver`.
- **When it runs.** The driver starts only in an `.app` whose Info.plist has
  both `SUFeedURL` and `SUPublicEDKey`; otherwise the status is "unavailable",
  with the reason.
- **Info.plist.**

  | Key | Value |
  | --- | --- |
  | `SUFeedURL` | `https://neelm0906.github.io/Mference/appcast.xml` |
  | `SUPublicEDKey` | the EdDSA public key (section 4) |
  | `SUEnableAutomaticChecks` | `false`, until the person chooses |
  | `SUAutomaticallyUpdate` | `false` |
  | `SUEnableSystemProfiling` | `false` |
  | `SUVerifyUpdateBeforeExtraction` | `true` |

- **The person's choices** (`AppSettings`):
  - First run offers an optional checkbox for automatic update checks.
  - Settings › Updates has toggles for automatic checks, automatic downloads
    (off by default) and beta versions (Sparkle's `beta` channel). It also
    has Check Now and the time of the last check.
  - The app menu has "Check for Updates…".
- **Offline mode** refuses every check, scheduled or asked for, and Check Now
  says why. Sparkle has no way to stop a session from outside, so an update
  already downloading when offline mode turns on finishes, and one already
  shown in Sparkle's window can still be installed.
- **Sparkle's own window** has an "automatically download and install"
  checkbox that writes Sparkle's setting directly. The service reads both
  settings back whenever that window closes, so Settings › Updates matches
  and the next launch keeps the choice.
- **Relaunch waits.** These hold the relaunch:
  - a chat answer, from send to finish (tool calls included), and any
    other generation by the engine;
  - a job on Apple's on-device model: a chat answer, a scan's fields, a
    meeting title, a mail's event;
  - a recording;
  - a model download: chat and image models, native installs, speech
    packages and Find's search models.

  "Update ready" offers Install Now or Later. Later only hides the notice.
  The service re-asks every 2 s and relaunches once nothing holds it.
  Installing goes through the normal quit path, so `AppRuntime` shuts down
  in order.
- **A session that ends** (an install error, the person cancelling) drops
  its waiting install, so no stale "Update ready" stays.
- **Quitting** drops a relaunch that is still waiting. It is the first quit
  step, so work stopping for the quit never sets the relaunch off. Sparkle
  may still install the ready update as the app terminates, without
  relaunching it.
- **Automatic downloads.** An update downloaded in the background installs
  when Mference quits; Sparkle does that itself. The driver returns false
  from `willInstallUpdateOnQuit`, because taking that block would stall
  every later check, a critical release's included. Settings' Install Now
  asks Sparkle to show the downloaded update in its window.
- An update never starts a model download.

## 3. Releasing an update

`App/Scripts/release.sh <version> --publish` on the maintainer's Mac:

1. **Prerequisites.** Before anything is built, the script checks:
   - Info.plist's version matches.
   - `CFBundleVersion` is a whole number above every `sparkle:version` in
     `site/appcast.xml`. Sparkle compares this number, not the version.
   - The keychain's EdDSA key matches `SUPublicEDKey`.
2. **Build.** It builds, notarizes and staples the app and the DMG, as for
   any release.
3. **Archive.** It zips the stapled app as `Mference-<version>.zip` and runs
   `generate_appcast` over a copy of `site/appcast.xml`:
   - stable versions roll out in phases (`--phased-rollout-interval 86400`);
   - a prerelease version goes to the `beta` channel;
   - `--critical` marks a security fix critical for every older version
     (refused for a prerelease, whose item would then have no channel);
   - deltas are off;
   - `App/ReleaseNotes/<version>.html`, an HTML fragment, is embedded as the
     item's release notes, which Sparkle's update window shows as what's
     new. The script stops if the item lacks them while the file is there.

   The script stops if the new item has no `sparkle:edSignature`.
   `generate_appcast` writes an unsigned item without a word when the app's
   key and the keychain's differ.
4. **Publish.** `publish_release_assets.sh` uploads the zip with the DMG to a
   draft. Publish the draft on GitHub.
5. **Then the feed, promptly.** Run
   `App/Scripts/release.sh <version> --install-appcast`. The phased rollout
   counts from the item's date, set when it was built, so a feed installed
   days later reaches everyone at once. It checks four things, then copies
   the appcast to `site/appcast.xml`:
   - the release was a fresh build, not `--no-build`;
   - the DMG downloads;
   - the hosted zip is the one this build signed;
   - `site/appcast.xml` has not changed since the build.

   Commit the copy and merge it; `pages.yml` publishes it. The reverse order
   would point installed copies at a 404.

## 4. The EdDSA key

- `generate_keys` made it once. The private key lives in the maintainer's
  login keychain, and a backup (`generate_keys -x`) is kept offline. The
  public half is `SUPublicEDKey`.
- The private key never goes into the repo, CI or a command line.
- Keep the backup: every installed copy checks each update against this
  key, and `SUVerifyUpdateBeforeExtraction` checks it before anything else.
  Without the private key, installed copies refuse every later update, and
  people have to download the next version by hand.

## 5. Pulling a bad release

Sparkle never downgrades. Remove the item from `site/appcast.xml` to stop the
rollout, then ship a fixed, higher version. Phased rollout keeps the affected
group small.

## 6. What a check sends

A check fetches `appcast.xml` from GitHub Pages; an update downloads from
GitHub Releases (which redirects to GitHub's download host). Each request
carries:
- the app and Sparkle versions, in its User-Agent;
- the preferred languages, in `Accept-Language`, like any request from the
  system's URL loading.

GitHub sees the IP address. System profiling is off, so nothing else is
sent. `site/privacy.html` and the first-run card say the same in plain
words.

## 7. Tests

All model-free:

- `UpdateServiceTests` drive `UpdateService` over `FakeUpdaterDriver`. They
  cover:
  - the first-run choice;
  - offline mode;
  - channels;
  - a relaunch held by running work, including an Apple-model answer, then
    released;
  - Install Now and Later;
  - quitting, which drops a waiting relaunch (also in `ShellRuntimeTests`);
  - a check while Sparkle's window is open, and a session that ends;
  - that Sparkle starts only in a signed release;
  - the shipped Info.plist keys.
- `UpdatesViewTests` cover Settings › Updates and the "Update ready" notice.
- `ShellBundleSelfCheckTests` cover the bundle check, Sparkle included.
- `App/Scripts/tests/test_release_scripts.py` covers:
  - the channel flags and the appcast guards;
  - `--install-appcast`: a matching zip, a zip from another build and a feed
    changed since the build;
  - a published release's zip, which an upload never replaces, even when
    listing the release fails (in `test_install_script.py`);
  - the Info.plist keys;
  - a key that does not match the keychain's, which stops the release before
    anything is built.
