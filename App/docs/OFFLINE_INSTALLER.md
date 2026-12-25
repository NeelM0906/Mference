# Offline Mac installer

The download is a single DMG for an Apple silicon Mac with macOS 26 or later and at least 16 GB of unified memory. Open **Install Mference**, review the destinations, choose **Install**, then **Open Mference**. The installer contains the app, Gemma 4 12B Mference R4 Q4_K_M and its F16 image projector. The two model files total 7,503,408,832 bytes. The app can start a local text chat without a second download, an account or a Mail or Calendar grant.

The current memory floor leaves room for the system, runtime and cache. The installer explains the limit on a smaller Mac. The standalone app can open there and explains why chat is limited. Qualifying a smaller-memory configuration requires its own device evidence.

## Building locally

Use a Git checkout for both development and signed images. The builder records the commit and working-tree status in the receipt. A source archive can still build the standalone app and run the [model-free engine checks](../../docs/ENGINE.md#metal-prefill-and-memory-checks).

Prepare the verified SearXNG cache as shown in the [developer instructions](../../README.md#for-developers). The standalone app supports independent [Sparkle updates](UPDATES.md). The bundle script includes the pins and redistribution notices before signing. Only the installer carries the GGUF files.

```sh
MFERENCE_SIGN_IDENTITY=- App/Scripts/bundle.sh
python3 -B App/Scripts/offline_installer.py build --development \
  --model-dir "$HOME/llm-models/gguf"
```

The inputs must already exist with the exact names from [ProductWeights.swift](../../Sources/MferenceEngine/ProductWeights.swift). The builder verifies size and SHA-256, stages the installer, mounts the image read-only, checks its signatures and model files, extracts the app and verifies it again. The build needs room for staging and the image. Allow roughly three times the payload size plus 1 GiB on the output volume.

Outputs go in a new `App/build/offline/<version>-<build>-development/` directory. Use `--output` for a different new directory. Only the DMG is installed. Its SHA-256 sidecar and `INSTALLER.json` record the build and checks. A development image is for local verification. Its app uses `ai.mference.app.dev`, has no update feed, and lives at `~/Applications/Mference Development.app`. Both editions can access the same user files and model library.

## Signed distribution

1. Check the version, build number, pins, licenses and release notes on a clean checkout. Build with the team's Developer ID Application identity and secure timestamps. For precompiled Metal libraries set `MFERENCE_METAL_TOOLS` to the Metal toolchain's `usr/bin` directory. If the release executable was just built from this checkout, `bundle.sh --developer-id --no-build` reuses it. Packaging strips local object paths from the shipping copies and keeps the original debug symbols with your build. If the path check rejects a stale build, rebuild from this checkout and regenerate the search runtime with `App/Scripts/searxng/prepare.sh --offline --force`.
2. With approval to send the signed app to Apple, run `notarize-app`. It accepts only `App/build/Mference.app`. It checks the team, source Info.plist, pins and archived app, then submits a temporary ZIP. Apple acceptance is recorded with the source revision and hashes in `App/build/APP-NOTARIZATION-<submission>.json`. The command then staples, validates the ticket and checks Gatekeeper. Confirm the command succeeded before continuing.
3. Build the signed installer candidate. Keep its `APP-NOTARIZATION-<submission>.json` in `App/build`. The builder matches the stapled executable to that receipt and the clean revision before staging. It records `appSubmission` and `executableSHA256` in `INSTALLER.json` and checks the extracted executable during packaging and finalization. Candidate assembly makes no notary submission.
4. With approval to send the full DMG including the weights to Apple, run `finalize`. It checks the candidate against the original clean revision, submits a copy and requires acceptance, stapling, Gatekeeper assessment and another image verification. The candidate stays intact. Both submissions use the local `MFERENCE_NOTARY_PROFILE` keychain profile, defaulting to `mference-notary`.

```sh
App/Scripts/bundle.sh --developer-id
python3 -B App/Scripts/offline_installer.py notarize-app
python3 -B App/Scripts/offline_installer.py build --developer-id \
  --model-dir "$HOME/llm-models/gguf" --output App/build/signed-candidate
python3 -B App/Scripts/offline_installer.py finalize \
  App/build/signed-candidate/*-candidate.dmg --output App/build/signed-release
```

These commands leave publishing and [Sparkle updates](UPDATES.md) separate. Keep the offline DMG on a host supporting a single multi-gigabyte file and HTTP range requests. [GitHub caps each release asset below 2 GiB](https://docs.github.com/en/repositories/releasing-projects-on-github/about-releases). Allow time to qualify the [Apple notarization workflow](https://developer.apple.com/documentation/security/customizing-the-notarization-workflow/) for this large payload.

## Installation and recovery

New release installs use `~/Applications/Mference.app`. An existing signed `/Applications/Mference.app` can be upgraded there with sufficient permissions. Quit both editions first. The installer refuses ambiguous copies, a different signing identity, downgrades, invalid links and changed files. It never elevates privileges. The models live independently at `~/llm-models/gguf`.

Setup checks space for missing weights, the app archive, extraction and a 1 GiB safety margin per affected volume. It hashes in bounded chunks and reads staged files back before publishing. It reuses matching weights and writes the app's verification stamps only after the final file moves. Activation swaps in the app last. On cancellation or failure it rolls back changes still under its control.

After a power loss, reopen the installer. Setup can reuse a completed copy in its private staging directory after checking file identity and hashing it again. Changed files and incomplete copies are left alone. Incomplete copies can occupy space until removed. Keep source files available locally and keep the disk image mounted until installation finishes.

**Open Mference** checks that the installed bundle still matches the expected identity, version, signature and Gemma file pins. It asks macOS to open this location with running-app substitution disabled, then checks the returned app's identifier and location. If another instance has started, quit it and try again.

If an existing model fails verification, check it in Settings › Models. Move the damaged file aside before retrying. Without the installer, the app can download the same two Gemma files after approval. The installer leaves conflicting user files in place. The installed app retains the model change notice and license texts under `Contents/Resources/Licenses`.

## Qualification

```sh
Scripts/test.sh -j 4 --package-path App/Scripts/OfflineInstaller
MFERENCE_TEST_OFFLINE_DMG=1 python3 -B App/Scripts/tests/test_offline_installer.py
```

The disk-image test installs twice into the same disposable home. Each pass starts with a fresh read-only mount and verifies the app and both model receipts after ejection. The second pass must replace the app in place while reusing the original model and projector files. The synthetic fixtures use ad hoc signatures and tiny files that must stay out of the app's model list.

To check a signed candidate or final DMG, keep its `INSTALLER.json` next to it and supply its absolute path. Allow space under `/private/tmp` for one model set, the installed app and a staged app update. After each ejection, the app's catalog reads the installed GGUF headers in the private home with a simulated 16 GiB memory limit. Only Gemma should be ready, with a positive context length and the matching image projector. This check never launches the app or runs a model.

```sh
MFERENCE_TEST_OFFLINE_IMAGE="/absolute/path/to/the-signed-image.dmg" \
  Scripts/test.sh -j 4 --package-path App --disable-automatic-resolution --filter OfflineImageInstallTests
```

Require a successful test exit and `MFERENCE_OFFLINE_INSTALL_OK release` with the expected version, build and commit for a final image. Before publishing, verify the actual browser download on a clean supported Mac, disconnect the network, install with quarantine intact, eject the DMG, open the installed app, and check first chat and recovery. Also verify update, relaunch, privacy grants and recovery on a previously installed copy. Real model checks follow the repository's separate run rules.
