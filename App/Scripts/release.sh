#!/usr/bin/env bash
# Build the downloadable Mference.dmg: Developer ID signed, notarized and
# stapled, so it opens on any Mac without a Gatekeeper warning; and the
# Sparkle update for installed copies: a zip of the same app and its
# EdDSA-signed appcast entry (App/docs/UPDATES.md).
#
#   App/Scripts/release.sh <version> [--check] [--no-build] [--publish] [--critical]
#   App/Scripts/release.sh <version> --install-appcast
#
#   <version>   must equal CFBundleShortVersionString in App/Resources/Info.plist
#               (bump it, and CFBundleVersion, in a commit first)
#   --check     check the prerequisites below and stop; builds nothing
#   --no-build  reuse the last release build of MferenceMac; not with
#               --publish, because the notes name HEAD as the commit built
#   --publish   upload Mference.dmg, its checksum and the notes to the GitHub
#               release v<version> through App/Scripts/publish_release_assets.sh,
#               which runs every check before uploading, creates a missing
#               release as a draft, and never publishes it, clears the
#               pre-release flag or moves a tag; the Sparkle zip goes with
#               the DMG
#   --critical  a security fix: Sparkle marks it critical, with no phased
#               rollout (otherwise a release reaches everyone over about a
#               week, and a version like 0.3.0-beta.1 goes to the beta
#               channel only); refused for a prerelease
#   --install-appcast
#               after the release is published on GitHub: checks that its
#               Mference.dmg downloads, that the hosted
#               Mference-<version>.zip is the one this build signed, and
#               that site/appcast.xml has not changed since the build, then
#               copies the new appcast there for a commit; pages.yml
#               publishes it once merged. Never the other way round: an
#               appcast that points at a missing zip fails every client.
#
# Prerequisites, all on the maintainer's Mac (the keychain never leaves it):
#   - a clean tree, whose commit is pushed when --publish is given;
#   - a "Developer ID Application" certificate of the Mference team,
#     WJG99LR2KK, in the login keychain, or its SHA-1 in
#     MFERENCE_SIGN_IDENTITY; a certificate of any other team is refused,
#     and so is a build whose TeamIdentifier is not that team;
#   - a notarytool keychain profile, MFERENCE_NOTARY_PROFILE (default
#     "mference-notary"), made once with an App Store Connect API key
#       xcrun notarytool store-credentials mference-notary \
#         --key AuthKey_<key ID>.p8 --key-id <key ID> --issuer <issuer ID>
#     or with --apple-id <Apple ID> --team-id <team ID> and an app-specific
#     password from account.apple.com;
#   - the SearXNG cache (bundle.sh runs `prepare.sh --offline`);
#   - Sparkle's tools, from the resolved package
#     (App/.build/artifacts/sparkle/Sparkle/bin; `swift package --package-path
#     App resolve`), and its EdDSA key in the login keychain, made once with
#       App/.build/artifacts/sparkle/Sparkle/bin/generate_keys
#     and backed up offline with `generate_keys -x <file>`. Its public key
#     (`generate_keys -p`) is SUPublicEDKey in App/Resources/Info.plist,
#     committed; the private key never leaves the keychain, and never goes on
#     a command line or into the repo;
#   - a CFBundleVersion, a whole number, above every sparkle:version in
#     site/appcast.xml (Sparkle compares this number, not the version).
#
# The first Developer ID release replaces the "Mference Local Signing" builds,
# so macOS asks once more for the permissions people gave it (calendars,
# reminders, mail, files and the rest) after that update; later Developer ID
# builds keep the grants.
#
# Steps: bundle.sh --developer-id (hardened runtime, secure timestamps, the
# bundled-Python check) → notarize the app → staple → a DMG holding the app
# and an Applications link → sign, notarize and staple the DMG → Gatekeeper
# assessment of both → the stapled app zipped for Sparkle → generate_appcast
# over site/appcast.xml and that zip (signed with the keychain's EdDSA key;
# minimum macOS read from the app; no deltas). Output in
# App/build/release/<version>/:
#   Mference.dmg          the same name in every release, so the stable link
#                         https://github.com/NeelM0906/Mference/releases/latest/download/Mference.dmg
#                         always serves the newest one
#   Mference.dmg.sha256   `shasum -a 256` line
#   RELEASE_NOTES.md      the GitHub release notes (titled "Mference <version>";
#                         publish_release_assets.sh reads a RELEASE_TITLE
#                         file instead when one is there, so it is cleared)
#   Mference-<version>.zip  the Sparkle update archive
#   appcast.xml           site/appcast.xml with this version added; when
#                         App/ReleaseNotes/<version>.html is there (an HTML
#                         fragment), its item embeds it, and Sparkle's update
#                         window shows it as what's new
#   RELEASE.txt           version, commit, identity, notarization IDs
#
# Never loads a model. Builds go through bundle.sh, so MFERENCE_LOCK applies.
set -euo pipefail

APP_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
REPO_DIR="$(cd "$APP_DIR/.." && pwd)"
PLIST="$APP_DIR/Resources/Info.plist"
GITHUB_REPO="NeelM0906/Mference"
SITE_APPCAST="$REPO_DIR/site/appcast.xml"
SPARKLE_BIN="$APP_DIR/.build/artifacts/sparkle/Sparkle/bin"
RELEASE_NOTES_DIR="$APP_DIR/ReleaseNotes"

usage() { awk 'NR > 1 && /^#/ { sub(/^# ?/, ""); print; next } NR > 1 { exit }' "$0"; }
die() { local code="$1"; shift; echo "release.sh: $*" >&2; exit "$code"; }
# A file's SHA-256, or "none" when it is not there.
file_sha256() { if [[ -f "$1" ]]; then shasum -a 256 "$1" | awk '{ print $1 }'; else echo none; fi; }

version=""
check_only=0
build=1
publish=0
critical=0
install_appcast=0
while [[ $# -gt 0 ]]; do
    case "$1" in
        --check) check_only=1; shift ;;
        --no-build) build=0; shift ;;
        --publish) publish=1; shift ;;
        --critical) critical=1; shift ;;
        --install-appcast) install_appcast=1; shift ;;
        -h|--help) usage; exit 0 ;;
        -*) die 64 "unknown argument: $1" ;;
        *)
            [[ -z "$version" ]] || die 64 "one version only (got $version and $1)"
            version="$1"; shift ;;
    esac
done
[[ -n "$version" ]] || { usage >&2; exit 64; }
if [[ "$publish" == 1 && "$build" == 0 ]]; then
    die 64 "--publish needs a fresh build: the notes name HEAD as the commit the files were built from"
fi
# Mference's own team. Fixed here, not read from the environment, so a stray
# export can never sign a release under another team.
TEAM_ID="WJG99LR2KK"
version="${version#v}"
[[ "$version" =~ ^[0-9]+\.[0-9]+\.[0-9]+(-[0-9A-Za-z.]+)?$ ]] \
    || die 64 "version must look like 0.3.0 or 0.3.0-beta.1, not $version"
if [[ "$critical" == 1 && "$version" == *-* ]]; then
    die 64 "--critical is for stable versions: a critical item has no channel, so a prerelease would reach every copy"
fi

# The appcast flags for a version: a prerelease (0.3.0-beta.1) goes to the
# beta channel only; --critical skips the phased rollout and marks the item
# critical for every older version; a stable release rolls out over about a
# week (86,400 s per group, seven groups).
# Sets CHANNEL_ARGS (generate_appcast's flags) and CHANNEL (for RELEASE.txt).
appcast_channel() {
    local version="$1" critical="$2"
    if [[ "$critical" == 1 ]]; then
        CHANNEL="critical"; CHANNEL_ARGS=(--critical-update-version "")
    elif [[ "$version" == *-* ]]; then
        CHANNEL="beta"; CHANNEL_ARGS=(--channel beta)
    else
        CHANNEL="stable, phased"; CHANNEL_ARGS=(--phased-rollout-interval 86400)
    fi
}
appcast_channel "$version" "$critical"
# For App/Scripts/tests: prints the flags, one bracketed word each, and stops.
if [[ "${MFERENCE_RELEASE_PRINT_CHANNEL:-}" == 1 ]]; then
    printf '[%s]' "${CHANNEL_ARGS[@]}"
    echo
    exit 0
fi

# 1. Prerequisites. Each failing one is reported; all are checked first.
problems=0
problem() { echo "  ✗ $*" >&2; problems=$((problems + 1)); }
ok() { echo "  ✓ $*"; }
echo "release.sh: checking prerequisites for $version"

plist_version="$(/usr/libexec/PlistBuddy -c 'Print :CFBundleShortVersionString' "$PLIST")"
build_number="$(/usr/libexec/PlistBuddy -c 'Print :CFBundleVersion' "$PLIST")"
if [[ "$plist_version" == "$version" ]]; then
    ok "Info.plist is $plist_version (build $build_number)"
else
    # Checked before anything touches the keychain or the network.
    die 65 "Info.plist says $plist_version, not $version: bump CFBundleShortVersionString and CFBundleVersion in a commit first"
fi

OUT="$APP_DIR/build/release/$version"
ZIP_NAME="Mference-$version.zip"
RELEASE_NOTES_HTML="$RELEASE_NOTES_DIR/$version.html"
DOWNLOAD_PREFIX="https://github.com/$GITHUB_REPO/releases/download/v$version/"

# --install-appcast: the last step, after the release is public. The
# appcast's signature and length describe the zip built here, and it was made
# from site/appcast.xml as it stood then: refuse a hosted zip from another
# build (a rebuild after --publish) and a feed that changed since (an item
# added or pulled, which the copy would undo).
if [[ "$install_appcast" == 1 ]]; then
    [[ -f "$OUT/appcast.xml" ]] || die 66 "no $OUT/appcast.xml: build the release first"
    [[ -f "$OUT/RELEASE.txt" ]] || die 66 "no $OUT/RELEASE.txt: build the release first"
    # --no-build packages whatever binary .build holds, from any commit.
    [[ "$(sed -n 's/^fresh_build=//p' "$OUT/RELEASE.txt")" == 1 ]] \
        || die 65 "$version was packaged with --no-build, from whatever binary .build held; build it fresh before installed copies get it"
    grep -qF "${DOWNLOAD_PREFIX}${ZIP_NAME}" "$OUT/appcast.xml" \
        || die 65 "$OUT/appcast.xml has no item for ${DOWNLOAD_PREFIX}${ZIP_NAME}"
    built_zip="$(sed -n 's/^sparkle_zip_sha256=//p' "$OUT/RELEASE.txt")"
    built_feed="$(sed -n 's/^site_appcast_sha256=//p' "$OUT/RELEASE.txt")"
    [[ -n "$built_zip" && -n "$built_feed" ]] || die 65 "$OUT/RELEASE.txt does not record the Sparkle zip and the feed it was built from: rebuild"
    [[ "$(file_sha256 "$SITE_APPCAST")" == "$built_feed" ]] \
        || die 65 "site/appcast.xml changed since $version was built; rebuild it from the current feed, or the copy would undo that change"
    code="$(curl -sSL -o /dev/null -w '%{http_code}' --head "${DOWNLOAD_PREFIX}Mference.dmg" || echo 000)"
    [[ "$code" == 200 ]] || die 69 "${DOWNLOAD_PREFIX}Mference.dmg answers $code; publish the release on GitHub first"
    echo "release.sh: Mference.dmg downloads"
    hosted="$(mktemp "${TMPDIR:-/tmp}/mference-hosted-zip.XXXXXX")"
    code="$(curl -sSL -o "$hosted" -w '%{http_code}' "${DOWNLOAD_PREFIX}${ZIP_NAME}" || echo 000)"
    hosted_sha="$(file_sha256 "$hosted")"
    rm -f "$hosted"
    [[ "$code" == 200 ]] || die 69 "${DOWNLOAD_PREFIX}${ZIP_NAME} answers $code; publish the release on GitHub first"
    [[ "$hosted_sha" == "$built_zip" ]] \
        || die 65 "the hosted $ZIP_NAME is not the one this appcast signs (built ${built_zip:0:12}, hosted ${hosted_sha:0:12}); upload this build's zip, or rebuild and publish"
    echo "release.sh: ${ZIP_NAME} downloads and matches this build"
    cp "$OUT/appcast.xml" "$SITE_APPCAST"
    echo "release.sh: copied to site/appcast.xml; commit it and merge, and pages.yml publishes it"
    exit 0
fi

# Sparkle compares CFBundleVersion: a whole number above every one published.
if [[ ! "$build_number" =~ ^[0-9]+$ ]]; then
    die 65 "CFBundleVersion must be a whole number, not $build_number"
fi
if [[ -f "$SITE_APPCAST" ]]; then
    published="$(sed -n 's:.*<sparkle\:version>\([0-9]*\)</sparkle\:version>.*:\1:p' "$SITE_APPCAST" | sort -n | tail -1)"
    if [[ -n "$published" && "$build_number" -le "$published" ]]; then
        die 65 "CFBundleVersion $build_number is not above $published, the newest in site/appcast.xml: bump it in a commit first"
    fi
fi

commit="$(git -C "$REPO_DIR" rev-parse HEAD)"
if [[ -z "$(git -C "$REPO_DIR" status --porcelain)" ]]; then
    ok "clean tree at ${commit:0:12}"
else
    problem "the tree has uncommitted changes; a release is built from a commit"
fi
if [[ "$publish" == 1 ]]; then
    if [[ -n "$(git -C "$REPO_DIR" branch -r --contains "$commit" 2>/dev/null)" ]]; then
        ok "commit is pushed"
    else
        problem "commit ${commit:0:12} is not on any remote branch; push it before --publish"
    fi
    if gh auth status >/dev/null 2>&1; then
        ok "gh is signed in"
    else
        problem "gh is not signed in (gh auth login)"
    fi
fi

# `  1) <SHA-1> "Developer ID Application: Name (TEAMID)"`, valid identities only.
identities="$(security find-identity -v -p codesigning 2>/dev/null || true)"
identity="${MFERENCE_SIGN_IDENTITY:-}"
if [[ -z "$identity" ]]; then
    identity_line="$(grep -F "\"Developer ID Application: " <<<"$identities" | grep -m1 -F "($TEAM_ID)\"" || true)"
else
    # By SHA-1 only, any case: a name could match part of another line.
    want="$(tr '[:lower:]' '[:upper:]' <<<"$identity")"
    identity_line=""
    [[ "$want" =~ ^[0-9A-F]{40}$ ]] \
        && identity_line="$(awk -v want="$want" '$2 == want { print; exit }' <<<"$identities")"
fi
identity="$(awk '{ print $2 }' <<<"$identity_line")"
if [[ -n "$identity" && "$identity_line" == *"\"Developer ID Application: "*"($TEAM_ID)\""* ]]; then
    ok "signing identity $(sed -E 's/.*"(.*)"/\1/' <<<"$identity_line")"
elif [[ -n "${MFERENCE_SIGN_IDENTITY:-}" ]]; then
    problem "MFERENCE_SIGN_IDENTITY=$MFERENCE_SIGN_IDENTITY is not the SHA-1 of a valid \"Developer ID Application: ... ($TEAM_ID)\" identity in the keychain"
else
    problem "no valid \"Developer ID Application: ... ($TEAM_ID)\" certificate in the keychain (developer.apple.com > Certificates > + > Developer ID Application)"
fi

profile="${MFERENCE_NOTARY_PROFILE:-mference-notary}"
if xcrun notarytool history --keychain-profile "$profile" >/dev/null 2>&1; then
    ok "notarytool profile \"$profile\" signs in"
else
    problem "notarytool profile \"$profile\" is missing or cannot sign in: xcrun notarytool store-credentials $profile --key <AuthKey .p8> --key-id <key ID> --issuer <issuer ID>"
fi

if [[ -n "$(/usr/libexec/PlistBuddy -c 'Print :SUFeedURL' "$PLIST" 2>/dev/null)" ]]; then
    ok "Info.plist has SUFeedURL"
else
    problem "Info.plist has no SUFeedURL"
fi
if [[ -x "$SPARKLE_BIN/generate_appcast" && -x "$SPARKLE_BIN/generate_keys" ]]; then
    ok "Sparkle's tools are in $SPARKLE_BIN"
    plist_key="$(/usr/libexec/PlistBuddy -c 'Print :SUPublicEDKey' "$PLIST" 2>/dev/null || true)"
    keychain_key="$("$SPARKLE_BIN/generate_keys" -p 2>/dev/null || true)"
    if [[ -z "$keychain_key" ]]; then
        problem "no Sparkle EdDSA key in the keychain: run $SPARKLE_BIN/generate_keys once, back it up with generate_keys -x <file>, and put the printed SUPublicEDKey in App/Resources/Info.plist in a commit"
    elif [[ -z "$plist_key" ]]; then
        problem "Info.plist has no SUPublicEDKey; add <key>SUPublicEDKey</key><string>$keychain_key</string> in a commit"
    elif [[ "$plist_key" != "$keychain_key" ]]; then
        problem "Info.plist's SUPublicEDKey is not the keychain's key ($keychain_key); installed copies would refuse this update"
    else
        ok "SUPublicEDKey matches the keychain's EdDSA key"
    fi
else
    problem "Sparkle's tools are missing from $SPARKLE_BIN: swift package --package-path App resolve"
fi

if [[ "$problems" -gt 0 ]]; then
    die 78 "$problems prerequisite(s) missing; nothing was built"
fi
if [[ "$check_only" == 1 ]]; then
    echo "release.sh: ready to release $version"
    exit 0
fi

APP="$APP_DIR/build/Mference.app"
WORK="$(mktemp -d)"
trap 'rm -rf "$WORK"' EXIT
mkdir -p "$OUT"
rm -f "$OUT/Mference.dmg" "$OUT/Mference.dmg.sha256" "$OUT/RELEASE.txt" "$OUT/RELEASE_NOTES.md" "$OUT/RELEASE_TITLE" \
    "$OUT/$ZIP_NAME" "$OUT/appcast.xml"

# Submit one file and wait. Prints the submission ID; on any status but
# Accepted, prints Apple's log and stops.
notarize() {
    local file="$1" result status id
    result="$WORK/notary-$(basename "$file").plist"
    echo "release.sh: notarizing $(basename "$file") (usually a few minutes)" >&2
    xcrun notarytool submit "$file" --keychain-profile "$profile" --wait --output-format plist > "$result"
    status="$(/usr/libexec/PlistBuddy -c 'Print :status' "$result" 2>/dev/null || echo unknown)"
    id="$(/usr/libexec/PlistBuddy -c 'Print :id' "$result" 2>/dev/null || echo unknown)"
    if [[ "$status" != "Accepted" ]]; then
        echo "release.sh: notarization of $(basename "$file") ended \"$status\" ($id); Apple's log:" >&2
        xcrun notarytool log "$id" --keychain-profile "$profile" >&2 || true
        exit 1
    fi
    echo "$id"
}

# 2. The app: signed for distribution, notarized, stapled.
bundle_args=(--developer-id)
[[ "$build" == 1 ]] || bundle_args+=(--no-build)
MFERENCE_SIGN_IDENTITY="$identity" "$APP_DIR/Scripts/bundle.sh" "${bundle_args[@]}"
# The notes and the release target name $commit, so the build must be of it:
# stop when a commit or an edit landed while bundle.sh ran.
if [[ "$(git -C "$REPO_DIR" rev-parse HEAD)" != "$commit" || -n "$(git -C "$REPO_DIR" status --porcelain)" ]]; then
    die 1 "the tree changed during the build (it started at ${commit:0:12}); nothing was notarized: run again on a clean tree"
fi
built_version="$(/usr/libexec/PlistBuddy -c 'Print :CFBundleShortVersionString' "$APP/Contents/Info.plist")"
[[ "$built_version" == "$version" ]] || die 1 "the built app says $built_version, not $version"
built_team="$(codesign -dvv "$APP" 2>&1 | sed -n 's/^TeamIdentifier=//p')"
[[ "$built_team" == "$TEAM_ID" ]] || die 1 "the built app is signed for team ${built_team:-none}, not $TEAM_ID"
codesign --verify --deep --strict "$APP"

ditto -c -k --keepParent "$APP" "$WORK/Mference.zip"
app_submission="$(notarize "$WORK/Mference.zip")"
xcrun stapler staple "$APP"
xcrun stapler validate "$APP"
spctl --assess --type execute --verbose=2 "$APP"

# 3. The DMG: the app beside a link to /Applications, so installing is one drag.
DMG_ROOT="$WORK/dmg"
mkdir -p "$DMG_ROOT"
ditto "$APP" "$DMG_ROOT/Mference.app"
ln -s /Applications "$DMG_ROOT/Applications"
hdiutil create -volname "Mference $version" -srcfolder "$DMG_ROOT" \
    -fs APFS -format ULFO -ov "$OUT/Mference.dmg" >/dev/null
codesign --force --sign "$identity" --timestamp "$OUT/Mference.dmg"
dmg_submission="$(notarize "$OUT/Mference.dmg")"
xcrun stapler staple "$OUT/Mference.dmg"
xcrun stapler validate "$OUT/Mference.dmg"
spctl --assess --type open --context context:primary-signature --verbose=2 "$OUT/Mference.dmg"

hdiutil verify "$OUT/Mference.dmg" >/dev/null
(cd "$OUT" && shasum -a 256 Mference.dmg > Mference.dmg.sha256 && shasum -a 256 -c Mference.dmg.sha256 >/dev/null)
sha="$(awk '{ print $1 }' "$OUT/Mference.dmg.sha256")"
cat > "$OUT/RELEASE_NOTES.md" <<EOF
Mference $version for Apple silicon Macs on macOS 26 or later, signed with Developer ID and notarized by Apple.

**Download the app:** get \`Mference.dmg\` below, open it and drag Mference to Applications.

**Or one line in Terminal** ([read the script first](https://github.com/$GITHUB_REPO/blob/main/install.sh)):

\`\`\`sh
curl -fsSL https://raw.githubusercontent.com/$GITHUB_REPO/main/install.sh | bash
\`\`\`

Coming from an earlier preview build: macOS asks once more for the permissions you gave Mference (calendars, reminders, mail, files and the rest), because this build is signed with Mference's Developer ID. Your chats and models stay.

- SHA-256 of Mference.dmg: \`$sha\`
- Built from: $commit
EOF

# 4. The Sparkle update: the stapled app, zipped, and the appcast with its
#    item (EdDSA signature from the keychain; minimum macOS read from the
#    app; no delta updates).
ditto -c -k --sequesterRsrc --keepParent "$APP" "$OUT/$ZIP_NAME"
APPCAST_DIR="$WORK/appcast"
mkdir -p "$APPCAST_DIR"
site_appcast_sha256="$(file_sha256 "$SITE_APPCAST")"
[[ ! -f "$SITE_APPCAST" ]] || cp "$SITE_APPCAST" "$APPCAST_DIR/appcast.xml"
cp "$OUT/$ZIP_NAME" "$APPCAST_DIR/"
appcast_args=(--download-url-prefix "$DOWNLOAD_PREFIX" --maximum-deltas 0
              --link "https://neelm0906.github.io/Mference/")
appcast_args+=("${CHANNEL_ARGS[@]}")
# What's new, for Sparkle's window: an HTML file named like the zip is the
# item's release notes, embedded in the feed (no file to host).
if [[ -f "$RELEASE_NOTES_HTML" ]]; then
    cp "$RELEASE_NOTES_HTML" "$APPCAST_DIR/${ZIP_NAME%.zip}.html"
    appcast_args+=(--embed-release-notes)
fi
"$SPARKLE_BIN/generate_appcast" "${appcast_args[@]}" "$APPCAST_DIR"
cp "$APPCAST_DIR/appcast.xml" "$OUT/appcast.xml"
# generate_appcast writes an unsigned item, without a word, when the app in
# the zip has no SUPublicEDKey; every installed copy would refuse it.
enclosure="$(grep -F "${DOWNLOAD_PREFIX}${ZIP_NAME}" "$OUT/appcast.xml" || true)"
[[ -n "$enclosure" ]] || die 1 "generate_appcast added no item for $ZIP_NAME"
[[ "$enclosure" == *'sparkle:edSignature="'* ]] || die 1 "the appcast item for $ZIP_NAME has no EdDSA signature"
if [[ -f "$RELEASE_NOTES_HTML" ]]; then
    # The new item only: earlier items carry notes of their own.
    new_item="$(awk -v url="${DOWNLOAD_PREFIX}${ZIP_NAME}" '
        /<item>/ { block = ""; inside = 1 }
        inside { block = block $0 "\n" }
        /<\/item>/ { if (index(block, url)) printf "%s", block; inside = 0 }' "$OUT/appcast.xml")"
    grep -q "<description" <<<"$new_item" \
        || die 1 "the appcast item for $ZIP_NAME has no release notes, though $RELEASE_NOTES_HTML is there"
fi

{
    echo "version=$version"
    echo "build=$build_number"
    echo "commit=$commit"
    echo "fresh_build=$build"
    echo "identity=$(codesign -dvv "$APP" 2>&1 | sed -n 's/^Authority=\(Developer ID Application:.*\)/\1/p')"
    echo "app_notarization=$app_submission"
    echo "dmg_notarization=$dmg_submission"
    echo "sha256=$(awk '{ print $1 }' "$OUT/Mference.dmg.sha256")"
    echo "sparkle_zip_sha256=$(shasum -a 256 "$OUT/$ZIP_NAME" | awk '{ print $1 }')"
    echo "sparkle_channel=$CHANNEL"
    echo "site_appcast_sha256=$site_appcast_sha256"
    echo "bytes=$(stat -f %z "$OUT/Mference.dmg")"
    echo "built_utc=$(date -u +%Y-%m-%dT%H:%M:%SZ)"
} > "$OUT/RELEASE.txt"
echo "release.sh: $OUT/Mference.dmg ($(du -h "$OUT/Mference.dmg" | awk '{ print $1 }'))"

# 5. Optional: upload through the shared, checked uploader (it attaches the
#    Sparkle zip with the DMG).
if [[ "$publish" == 1 ]]; then
    "$APP_DIR/Scripts/publish_release_assets.sh" "$version" "$commit" "$OUT"
fi
echo "release.sh: once v$version is published, run: App/Scripts/release.sh $version --install-appcast"
