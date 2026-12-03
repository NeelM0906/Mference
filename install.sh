#!/usr/bin/env bash
# Install Mference with one line:
#
#   curl -fsSL https://raw.githubusercontent.com/NeelM0906/Mference/main/install.sh | bash
#
# Downloads Mference.dmg and its checksum from the latest GitHub release,
# checks the SHA-256, mounts the disk image read-only, and copies
# Mference.app to /Applications (or
# ~/Applications when /Applications is not writable). An existing
# Mference.app is moved to the Trash first, never deleted; your chats,
# settings and models live outside the app and are not touched.
#
# Until the app is signed with a Developer ID, this is the way to install it
# without the Gatekeeper warning: a file curl downloads is not marked as
# downloaded from the internet, so macOS opens it directly. Read this script
# before you pipe it to bash; it does nothing beyond what is written here.
#
# Environment (for testing a release before it is published):
#   MFERENCE_INSTALL_BASE_URL  where Mference.dmg and Mference.dmg.sha256 are
#                              (default: the latest GitHub release)
#   MFERENCE_INSTALL_DIR       where Mference.app goes (default above)
#
# Everything runs inside main(), called on the last line, so a download cut
# short runs nothing.
set -euo pipefail

main() {
    local base_url="${MFERENCE_INSTALL_BASE_URL:-https://github.com/NeelM0906/Mference/releases/latest/download}"
    local app_name="Mference.app"
    local dmg_name="Mference.dmg"

    say() { printf 'mference: %s\n' "$*"; }
    fail() { printf 'mference: %s\n' "$*" >&2; exit 1; }

    # 1. This Mac: Apple silicon, macOS 26 or later.
    [[ "$(uname -s)" == "Darwin" ]] || fail "Mference runs on macOS only."
    [[ "$(uname -m)" == "arm64" ]] || fail "Mference needs a Mac with Apple silicon (M1 or later)."
    local macos major
    macos="$(sw_vers -productVersion)"
    major="${macos%%.*}"
    [[ "$major" =~ ^[0-9]+$ && "$major" -ge 26 ]] || fail "Mference needs macOS 26 or later; this Mac has macOS $macos."
    command -v curl >/dev/null || fail "curl is missing."
    command -v ditto >/dev/null || fail "ditto is missing."
    command -v hdiutil >/dev/null || fail "hdiutil is missing."
    command -v shasum >/dev/null || fail "shasum is missing."

    # 2. Where it goes.
    local dest="${MFERENCE_INSTALL_DIR:-}"
    if [[ -z "$dest" ]]; then
        if [[ -w /Applications ]]; then dest="/Applications"; else dest="$HOME/Applications"; fi
    fi
    mkdir -p "$dest"
    [[ -w "$dest" ]] || fail "cannot write to $dest."
    local target="$dest/$app_name"
    if pgrep -f "$target/Contents/MacOS/" >/dev/null 2>&1; then
        fail "Mference is running from $target. Quit it (⌘Q) and run this again."
    fi

    # 3. Download and check.
    # Global, not local: the EXIT trap runs after main has returned. It
    # unmounts the disk image before removing the work folder.
    mference_work="$(mktemp -d "${TMPDIR:-/tmp}/mference-install.XXXXXX")"
    trap 'hdiutil detach -quiet "$mference_work/mnt" >/dev/null 2>&1 || true; rm -rf "$mference_work"' EXIT
    local work="$mference_work"
    say "downloading $dmg_name from $base_url"
    curl --fail --location --retry 3 --progress-bar -o "$work/$dmg_name" "$base_url/$dmg_name" \
        || fail "download failed: $base_url/$dmg_name"
    curl --fail --location --retry 3 --silent --show-error -o "$work/$dmg_name.sha256" "$base_url/$dmg_name.sha256" \
        || fail "download failed: $base_url/$dmg_name.sha256"
    local want got
    want="$(awk 'NR == 1 { print tolower($1) }' "$work/$dmg_name.sha256")"
    [[ "$want" =~ ^[0-9a-f]{64}$ ]] || fail "$dmg_name.sha256 does not hold a SHA-256."
    got="$(shasum -a 256 "$work/$dmg_name" | awk '{ print $1 }')"
    [[ "$got" == "$want" ]] || fail "checksum mismatch for $dmg_name (expected $want, got $got); nothing was installed."
    say "checksum OK"

    # 4. Mount read-only and check the bundle.
    mkdir "$work/mnt"
    # Output silenced: newer macOS prints a deprecation notice here, while
    # `diskutil image attach` does not exist on every supported release.
    hdiutil attach -nobrowse -readonly -noautoopen -mountpoint "$work/mnt" "$work/$dmg_name" >/dev/null 2>&1 \
        || fail "could not open $dmg_name."
    [[ -x "$work/mnt/$app_name/Contents/MacOS/Mference" ]] \
        || fail "$dmg_name does not hold $app_name; nothing was installed."

    # 5. Swap it in. The old copy goes to the Trash, so nothing is lost.
    if [[ -e "$target" ]]; then
        local trash="$HOME/.Trash/Mference $(date +%Y-%m-%d-%H%M%S).app"
        mkdir -p "$HOME/.Trash"
        mv "$target" "$trash" || fail "could not move the old $target to the Trash."
        say "moved the old copy to the Trash"
    fi
    ditto "$work/mnt/$app_name" "$target" || fail "could not copy $app_name to $dest."
    hdiutil detach -quiet "$work/mnt" >/dev/null 2>&1 || true

    local version
    version="$(/usr/libexec/PlistBuddy -c 'Print CFBundleShortVersionString' "$target/Contents/Info.plist" 2>/dev/null || echo unknown)"
    say "installed Mference $version in $target"
    say "open it with: open \"$target\""
}

main "$@"
