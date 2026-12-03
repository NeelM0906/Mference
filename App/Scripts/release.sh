#!/usr/bin/env bash
# Build the downloadable Mference.dmg: Developer ID signed, notarized and
# stapled, so it opens on any Mac without a Gatekeeper warning.
#
#   App/Scripts/release.sh <version> [--check] [--no-build] [--publish]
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
#               pre-release flag or moves a tag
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
#   - the SearXNG cache (bundle.sh runs `prepare.sh --offline`).
#
# The first Developer ID release replaces the "Mference Local Signing" builds,
# so macOS asks once more for the permissions people gave it (calendars,
# reminders, mail, files and the rest) after that update; later Developer ID
# builds keep the grants.
#
# Steps: bundle.sh --developer-id (hardened runtime, secure timestamps, the
# bundled-Python check) → notarize the app → staple → a DMG holding the app
# and an Applications link → sign, notarize and staple the DMG → Gatekeeper
# assessment of both. Output in App/build/release/<version>/:
#   Mference.dmg          the same name in every release, so the stable link
#                         https://github.com/NeelM0906/Mference/releases/latest/download/Mference.dmg
#                         always serves the newest one
#   Mference.dmg.sha256   `shasum -a 256` line
#   RELEASE_NOTES.md      the GitHub release notes (titled "Mference <version>";
#                         publish_release_assets.sh reads a RELEASE_TITLE
#                         file instead when one is there, so it is cleared)
#   RELEASE.txt           version, commit, identity, notarization IDs
#
# Never loads a model. Builds go through bundle.sh, so MFERENCE_LOCK applies.
set -euo pipefail

APP_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
REPO_DIR="$(cd "$APP_DIR/.." && pwd)"
PLIST="$APP_DIR/Resources/Info.plist"
GITHUB_REPO="NeelM0906/Mference"

usage() { awk 'NR > 1 && /^#/ { sub(/^# ?/, ""); print; next } NR > 1 { exit }' "$0"; }
die() { local code="$1"; shift; echo "release.sh: $*" >&2; exit "$code"; }

version=""
check_only=0
build=1
publish=0
while [[ $# -gt 0 ]]; do
    case "$1" in
        --check) check_only=1; shift ;;
        --no-build) build=0; shift ;;
        --publish) publish=1; shift ;;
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

if [[ "$problems" -gt 0 ]]; then
    die 78 "$problems prerequisite(s) missing; nothing was built"
fi
if [[ "$check_only" == 1 ]]; then
    echo "release.sh: ready to release $version"
    exit 0
fi

OUT="$APP_DIR/build/release/$version"
APP="$APP_DIR/build/Mference.app"
WORK="$(mktemp -d)"
trap 'rm -rf "$WORK"' EXIT
mkdir -p "$OUT"
rm -f "$OUT/Mference.dmg" "$OUT/Mference.dmg.sha256" "$OUT/RELEASE.txt" "$OUT/RELEASE_NOTES.md" "$OUT/RELEASE_TITLE"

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
{
    echo "version=$version"
    echo "build=$build_number"
    echo "commit=$commit"
    echo "identity=$(codesign -dvv "$APP" 2>&1 | sed -n 's/^Authority=\(Developer ID Application:.*\)/\1/p')"
    echo "app_notarization=$app_submission"
    echo "dmg_notarization=$dmg_submission"
    echo "sha256=$(awk '{ print $1 }' "$OUT/Mference.dmg.sha256")"
    echo "bytes=$(stat -f %z "$OUT/Mference.dmg")"
    echo "built_utc=$(date -u +%Y-%m-%dT%H:%M:%SZ)"
} > "$OUT/RELEASE.txt"
echo "release.sh: $OUT/Mference.dmg ($(du -h "$OUT/Mference.dmg" | awk '{ print $1 }'))"

# 4. Optional: upload through the shared, checked uploader.
if [[ "$publish" == 1 ]]; then
    "$APP_DIR/Scripts/publish_release_assets.sh" "$version" "$commit" "$OUT"
fi
