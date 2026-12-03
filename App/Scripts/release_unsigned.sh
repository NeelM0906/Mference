#!/usr/bin/env bash
# Package Mference.app as an unsigned preview DMG on this Mac, for testing
# the download and install.sh without Apple's notary service. Releases
# themselves are signed and notarized by App/Scripts/release.sh.
#
#   App/Scripts/release_unsigned.sh <version> [--no-build] [--publish]
#
#   <version>   must match CFBundleShortVersionString in App/Resources/Info.plist
#   --no-build  package the existing App/build/Mference.app as it is
#   --publish   refused: releases are Developer ID signed and notarized from
#               0.2.2 on and go out through App/Scripts/release.sh. An
#               unsigned upload would replace the notarized Mference.dmg on
#               the same release, so this script only packages locally.
#
# Steps: prerequisites (version, clean tree) → App/Scripts/bundle.sh (signs
# with the "Mference Local Signing" identity when the keychain has it, so
# macOS keeps Calendar, Mail and file permissions across updates; ad hoc
# otherwise) → App/build/release-unsigned/Mference.dmg (the app beside an
# Applications link, compressed APFS, the same layout and name the signed
# release uses) → Mference.dmg.sha256 ("<sha256>  Mference.dmg", the form
# install.sh and `shasum -c` read) → RELEASE_NOTES.md.
#
# The asset names stay the same in every release, so
# releases/latest/download/Mference.dmg is a stable link for install.sh and
# the README. Not notarized: a browser download shows the Gatekeeper warning
# until it is opened once through System Settings > Privacy & Security >
# Open Anyway; the curl | bash installer does not, because curl does not mark
# what it downloads.
#
# Builds go through bundle.sh, which honours MFERENCE_LOCK; on the shared
# machine run this as `scratch/program/lock.sh build -- App/Scripts/release_unsigned.sh ...`.
set -euo pipefail

APP_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
REPO_DIR="$(cd "$APP_DIR/.." && pwd)"
APP_BUNDLE="$APP_DIR/build/Mference.app"
OUT_DIR="$APP_DIR/build/release-unsigned"  # never release.sh's build/release/<version>/
REPO_SLUG="NeelM0906/Mference"

usage() { awk 'NR > 1 && /^#/ { sub(/^# ?/, ""); print; next } NR > 1 { exit }' "$0"; }

version=""
build=1
publish=0
while [[ $# -gt 0 ]]; do
    case "$1" in
        --no-build) build=0; shift ;;
        --publish) publish=1; shift ;;
        -h|--help) usage; exit 0 ;;
        -*) echo "release_unsigned.sh: unknown argument: $1" >&2; exit 64 ;;
        *)
            [[ -z "$version" ]] || { echo "release_unsigned.sh: one version only" >&2; exit 64; }
            version="$1"; shift ;;
    esac
done
[[ -n "$version" ]] || { usage >&2; exit 64; }
if [[ "$publish" == 1 ]]; then
    echo "release_unsigned.sh: --publish is retired: releases are signed and notarized, so publish with App/Scripts/release.sh <version> --publish" >&2
    exit 64
fi
[[ "$version" =~ ^[0-9]+\.[0-9]+\.[0-9]+$ ]] || { echo "release_unsigned.sh: version must look like 1.2.3, not $version" >&2; exit 64; }

# 1. Prerequisites.
plist_version="$(/usr/libexec/PlistBuddy -c 'Print CFBundleShortVersionString' "$APP_DIR/Resources/Info.plist")"
[[ "$plist_version" == "$version" ]] || {
    echo "release_unsigned.sh: Info.plist says $plist_version, not $version: bump CFBundleShortVersionString and CFBundleVersion in a commit first" >&2
    exit 65
}
[[ -z "$(git -C "$REPO_DIR" status --porcelain)" ]] || {
    echo "release_unsigned.sh: the working tree has uncommitted changes; a release is built from a commit" >&2
    exit 65
}
commit="$(git -C "$REPO_DIR" rev-parse HEAD)"

# 2. Build and bundle.
if [[ "$build" == 1 ]]; then
    "$APP_DIR/Scripts/bundle.sh"
else
    "$APP_DIR/Scripts/bundle.sh" --no-build
fi
built_version="$(/usr/libexec/PlistBuddy -c 'Print CFBundleShortVersionString' "$APP_BUNDLE/Contents/Info.plist")"
[[ "$built_version" == "$version" ]] || { echo "release_unsigned.sh: $APP_BUNDLE is $built_version, not $version" >&2; exit 1; }
codesign --verify --strict "$APP_BUNDLE"
authority="$(codesign -dv --verbose=2 "$APP_BUNDLE" 2>&1 | sed -n 's/^Authority=//p' | head -1)"
signed_with="${authority:-ad hoc}"

# 3. Disk image, checksum, notes.
rm -rf "$OUT_DIR"
mkdir -p "$OUT_DIR"
dmg_root="$(mktemp -d "${TMPDIR:-/tmp}/mference-dmg.XXXXXX")"
trap 'rm -rf "$dmg_root"' EXIT
ditto "$APP_BUNDLE" "$dmg_root/Mference.app"
ln -s /Applications "$dmg_root/Applications"
hdiutil create -volname "Mference $version" -srcfolder "$dmg_root" \
    -fs APFS -format ULFO -ov "$OUT_DIR/Mference.dmg" >/dev/null
hdiutil verify "$OUT_DIR/Mference.dmg" >/dev/null
(cd "$OUT_DIR" && shasum -a 256 Mference.dmg > Mference.dmg.sha256 && shasum -a 256 -c Mference.dmg.sha256 >/dev/null)
sha="$(awk '{ print $1 }' "$OUT_DIR/Mference.dmg.sha256")"

cat > "$OUT_DIR/RELEASE_NOTES.md" <<EOF
Mference $version, an unsigned preview for Apple silicon Macs on macOS 26 or later.

This local test build is not signed with Mference's Developer ID or notarized; the published releases are. There are three ways to install it.

**One line in Terminal** (no Gatekeeper warning; [read the script first](https://github.com/$REPO_SLUG/blob/main/install.sh)):

\`\`\`sh
curl -fsSL https://raw.githubusercontent.com/$REPO_SLUG/main/install.sh | bash
\`\`\`

**Download the app:** get \`Mference.dmg\` below, open it and drag Mference to Applications. The first time you open it macOS says it cannot verify the app: click Done, open System Settings > Privacy & Security, scroll to "Mference was blocked", click Open Anyway and confirm. You do this once.

**Build from source** with Xcode 26: see [Get started](https://github.com/$REPO_SLUG#get-started).

SHA-256 of \`Mference.dmg\`: \`$sha\`
Built from $commit. Signed with: $signed_with
EOF

echo "release_unsigned.sh: $OUT_DIR/Mference.dmg"
echo "release_unsigned.sh: sha256 $sha"
echo "release_unsigned.sh: signed with: $signed_with"
