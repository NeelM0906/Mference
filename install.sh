#!/usr/bin/env bash
# Install Mference with one line:
#
#   curl -fsSL https://raw.githubusercontent.com/NeelM0906/Mference/main/install.sh | bash
#
# Downloads Mference.dmg and its checksum from the latest GitHub release,
# checks the SHA-256, mounts the disk image read-only, and copies
# Mference.app to /Applications (or
# ~/Applications when /Applications is not writable). The new copy is staged
# beside the old one first; only then does an existing Mference.app go to the
# Trash (never deleted), and if the Trash refuses it, it stays installed and
# nothing changes. Your chats, settings and models live outside the app and
# are not touched.
#
# The same Mference.dmg the Download button serves (signed with Developer ID
# and notarized from 0.2.2 on), installed from Terminal: it checks the
# SHA-256 and signing identity before replacing an older copy. Read this script
# before you pipe it to bash; it does nothing beyond what is written here.
#
# Environment (for testing a release before it is published):
#   MFERENCE_INSTALL_BASE_URL  where Mference.dmg and Mference.dmg.sha256 are
#                              (default: the latest GitHub release)
#   MFERENCE_INSTALL_DIR       where Mference.app goes (default above)
#   MFERENCE_INSTALL_TRASH_CMD the command that moves the old copy to the
#                              Trash (default /usr/bin/trash; without it, a
#                              move into ~/.Trash); the tests set it
#
# Everything runs inside main(), called on the last line, so a download cut
# short runs nothing.
set -euo pipefail

# Globals, not locals: the EXIT trap runs after main has returned.
mference_work=""
mference_staging=""
mference_kept=""

# Whether something is mounted at $1. The mount table is read whole, not
# piped, so an early exit cannot make a mounted image look unmounted; if it
# cannot be read, the answer is yes, the safe one for the cleanup below.
mference_mounted() {
    local table
    table="$(mount)" || return 0
    [[ "$table" == *" on $1 ("* ]]
}

# Removes a half-copied new app, unmounts the disk image, then removes the
# work folder, but never while the image is still mounted inside it. A step
# that fails does not stop the ones after it.
mference_cleanup() {
    set +e
    if [[ -n "$mference_staging" ]] && ! rm -rf "$mference_staging"; then
        printf 'mference: could not remove the half-copied %s; delete it\n' "$mference_staging" >&2
    fi
    if [[ -n "$mference_kept" && -e "$mference_kept" ]]; then
        local kept_target="${mference_kept%/*}/Mference.app"
        if [[ -e "$kept_target" ]]; then
            # Stopped before the old copy left: it stays as it was, so the
            # hidden new copy goes, as when the Trash refuses the old one.
            if rm -rf "$mference_kept"; then
                printf 'mference: %s is still installed as it was; nothing changed\n' "$kept_target" >&2
            else
                printf 'mference: %s is still installed as it was; remove the unused new copy with: rm -rf %q\n' \
                    "$kept_target" "$mference_kept" >&2
            fi
        else
            # The staged copy is hidden in Finder, so give the command that
            # finishes the install.
            printf 'mference: the new copy is kept at %s; to finish the install, run: mv %q %q\n' \
                "$mference_kept" "$mference_kept" "$kept_target" >&2
        fi
    fi
    # Only ever a folder this script made, whatever went wrong before.
    [[ "$mference_work" == */mference-install.?????? && -d "$mference_work" ]] || return 0
    local mnt="$mference_work/mnt"
    if mference_mounted "$mnt"; then
        hdiutil detach -quiet "$mnt" >/dev/null 2>&1 \
            || hdiutil detach -quiet -force "$mnt" >/dev/null 2>&1 || true
    fi
    if mference_mounted "$mnt"; then
        printf 'mference: could not unmount %s; eject it in Finder, then delete %s\n' "$mnt" "$mference_work" >&2
        return 0
    fi
    rm -rf "$mference_work"
}

# Moves one item to the Trash: the trash command when there is one, else a
# move into ~/.Trash under a name no earlier copy has.
mference_trash() {
    local item="$1"
    local trash_cmd="${MFERENCE_INSTALL_TRASH_CMD:-/usr/bin/trash}"
    if [[ -x "$trash_cmd" ]]; then
        "$trash_cmd" "$item" || return 1
    else
        mkdir -p "$HOME/.Trash" || return 1
        local stem="Mference $(date +%Y-%m-%d-%H%M%S)" dest n=2
        dest="$HOME/.Trash/$stem.app"
        while [[ -e "$dest" ]]; do dest="$HOME/.Trash/$stem $n.app"; n=$((n + 1)); done
        mv "$item" "$dest" || return 1
    fi
    [[ ! -e "$item" ]]
}

main() {
    local base_url="${MFERENCE_INSTALL_BASE_URL:-https://github.com/NeelM0906/Mference/releases/latest/download}"
    local app_name="Mference.app"
    local dmg_name="Mference.dmg"

    say() { printf 'mference: %s\n' "$*"; }
    fail() { printf 'mference: %s\n' "$*" >&2; exit 1; }

    # 1. This Mac: Apple silicon, macOS 26 or later.
    [[ "$(uname -s)" == "Darwin" ]] || fail "Mference runs on macOS only."
    # The hardware, not `uname -m`, which says x86_64 in a Terminal running
    # under Rosetta.
    local sysctl_cmd
    sysctl_cmd="$(command -v sysctl || echo /usr/sbin/sysctl)"
    [[ "$("$sysctl_cmd" -n hw.optional.arm64 2>/dev/null)" == "1" ]] || fail "Mference needs a Mac with Apple silicon (M1 or later)."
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
    if [[ -z "${MFERENCE_INSTALL_DIR:-}" && "$dest" != "/Applications" && -e "/Applications/$app_name" ]]; then
        say "note: /Applications/$app_name is not writable for you and stays as it is; open the copy in $dest, or ask an administrator to remove the old one"
    fi
    if pgrep -f "$target/Contents/MacOS/" >/dev/null 2>&1; then
        fail "Mference is running from $target. Quit it (⌘Q) and run this again."
    fi

    # 3. Download and check. The physical path, so `mount` lists the image
    # under the same name the cleanup looks for.
    trap mference_cleanup EXIT
    # Without these, bash 3.2 runs the EXIT trap on SIGTERM or SIGHUP (a
    # closed Terminal window) without waiting for the running command, so the
    # cleanup could judge the old copy still installed while the Trash is
    # still moving it. With them it waits, then exits through the trap.
    trap 'exit 143' TERM
    trap 'exit 129' HUP
    local made
    made="$(mktemp -d "${TMPDIR:-/tmp}/mference-install.XXXXXX")" \
        || fail "could not make a temporary folder in ${TMPDIR:-/tmp}; nothing was installed."
    [[ -n "$made" && -d "$made" ]] || fail "could not make a temporary folder; nothing was installed."
    mference_work="$(cd "$made" && pwd -P)" || fail "could not open $made; nothing was installed."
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

    # 5. Stage the new copy beside the old one, then swap. Until the old copy
    # is in the Trash, a failure leaves it installed as it was.
    mference_staging="$dest/.$app_name.installing.$$"
    rm -rf "$mference_staging"
    ditto "$work/mnt/$app_name" "$mference_staging" \
        || fail "could not copy $app_name to $dest; nothing was installed."
    hdiutil detach -quiet "$work/mnt" >/dev/null 2>&1 || true
    # Check the exact copy about to replace the app, before moving anything
    # to the Trash. This installer also runs standalone through curl | bash.
    local standard_requirement previous incoming_id
    standard_requirement='identifier "ai.mference.app" and anchor apple generic and certificate 1[field.1.2.840.113635.100.6.2.6] exists and certificate leaf[field.1.2.840.113635.100.6.1.13] exists and certificate leaf[subject.OU] = WJG99LR2KK'
    incoming_id="$(/usr/libexec/PlistBuddy -c 'Print :CFBundleIdentifier' "$mference_staging/Contents/Info.plist")"
    if [[ "$base_url" == file://* && "$incoming_id" == ai.mference.app.dev ]]; then
        # Local release_unsigned.sh previews have their own privacy identity.
        if [[ -e "$target" && "$(/usr/libexec/PlistBuddy -c 'Print :CFBundleIdentifier' "$target/Contents/Info.plist")" != ai.mference.app.dev ]]; then
            fail "a local preview cannot replace Standard. Use a separate test directory."
        fi
    else
        [[ "$incoming_id" == ai.mference.app ]] &&
            codesign --verify --deep --strict -R="$standard_requirement" "$mference_staging" \
            || fail "invalid Mference Standard signature; nothing was installed."
        if [[ -e "$target" ]]; then
            previous="$(codesign -d -r- "$target" 2>&1 | sed -n 's/^designated => //p')" || previous=""
            [[ -n "$previous" ]] && codesign --verify --strict -R="$previous" "$mference_staging" \
                || fail "signing identity changed or could not be verified. Keeping $target and its permissions."
        fi
    fi
    # From here the staged copy is kept on every exit: once the old copy is
    # in the Trash, it is the only one.
    local staged="$mference_staging"
    mference_kept="$staged"
    mference_staging=""
    if [[ -e "$target" ]]; then
        if ! mference_trash "$target"; then
            mference_kept=""
            rm -rf "$staged"
            fail "could not move the old $target to the Trash; it is still installed, and nothing changed."
        fi
        say "moved the old copy to the Trash"
    fi
    mv "$staged" "$target" || fail "could not move the new copy into $target."

    local version
    version="$(/usr/libexec/PlistBuddy -c 'Print CFBundleShortVersionString' "$target/Contents/Info.plist" 2>/dev/null || echo unknown)"
    say "installed Mference $version in $target"
    say "open it with: open \"$target\""
}

main "$@"
