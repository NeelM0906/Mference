#!/usr/bin/env bash
# Launch the Mac app's real UI over fake services: the UI harness.
#
#   App/Scripts/ui-harness.sh [--no-build] [--build-only] [--keep-home] [fixture-dir] [-- app arguments]
#   App/Scripts/ui-harness.sh --quit
#   App/Scripts/ui-harness.sh --defaults-suite   # this checkout's harness defaults suite
#
# Debug builds only, and never a model or the network: a scripted engine
# answers chat from the fixture's chat.json, stores and settings live in
# memory, Find reads the fixture's own folder, Mail and Calendar are
# in-memory. See App/docs/UI_HARNESS.md for the fixture format.
#
# 1. Builds `MferenceMac` in debug (-j 4) through `lock.sh build --` (the
#    machine's build rules: exit 3 while the quiet flag is set; wait, don't
#    loop). MFERENCE_LOCK names the lock.sh; by default the main checkout's
#    scratch/program/lock.sh; without one it builds directly. Where the
#    machine has its own build queue, build through that instead
#    (`swift build -j 4 --package-path App --product MferenceMac`) and pass
#    --no-build.
# 2. Assembles App/build/ui-harness/Mference Harness.app: bundle ID
#    ai.mference.app.uiharness in every checkout (one computer-use grant),
#    never ai.mference.app; the resource bundles, fonts, icon and Sparkle; ad
#    hoc signed with no entitlements. Its Info.plist carries the harness
#    environment (LSEnvironment), so opening it from Finder or `open` is a
#    harness launch too, and the app refuses to run on the real services
#    under this bundle ID. The harness never asks for a privacy permission
#    (a fake broker answers); launched from a shell, macOS may attribute
#    file access to the terminal, so the terminal's own grants apply.
# 3. Launches it with MFERENCE_UI_HARNESS=<fixture-dir>, CFFIXED_USER_HOME,
#    HOME and TMPDIR inside App/build/ui-harness/home, and
#    MFERENCE_UI_HARNESS_DEFAULTS naming this checkout's own defaults suite
#    (ai.mference.app.uiharness.<short hash of this App/ path>): cfprefsd keeps
#    defaults in the real ~/Library/Preferences whatever the home is, so the
#    suite, not the home, keeps two worktrees' harness preferences apart. The
#    home and the suite are wiped at each launch unless --keep-home. It never opens
#    /Applications/Mference.app or reads ~/Library/Application Support/Mference.
#
# --build-only prepares the signed app and its isolated home for a later
# LaunchServices launch (Offstage). --no-build skips Swift compilation only.
# Default fixture: App/Fixtures/UIHarness/default. App/Fixtures/UIHarness/empty
# has empty Mail, Calendar, Notes and Find.
# Quit: the app's own menu (Mference Harness > Quit, or ⌘Q), or
# `ui-harness.sh --quit`. Log: App/build/ui-harness/harness.log.
# Arguments after `--` go to the app; defaults can be set that way, e.g.
# `-- -shell.appearance dark` (or light) for dark-mode checks. Diagnostics the
# app already reads work here too: MFERENCE_CAPTURE_SECTION=notes opens on Notes.
set -euo pipefail

# The resolved path: LaunchServices starts the app by it, and the defaults
# suite's hash must not change with how the checkout is spelled.
APP_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd -P)"
OUT_DIR="$APP_DIR/build/ui-harness"
BUNDLE_ID="ai.mference.app.uiharness"
# One defaults suite per checkout (see 3.): wiping it never touches another
# worktree's running harness.
DEFAULTS_SUITE="$BUNDLE_ID.$(printf '%s' "$APP_DIR" | shasum | cut -c1-8)"
APP_NAME="Mference Harness"
APP_BUNDLE="$OUT_DIR/$APP_NAME.app"
HOME_DIR="$OUT_DIR/home"
LOG="$OUT_DIR/harness.log"
RESOURCES_SRC="$APP_DIR/Resources"

build=1
build_only=0
keep_home=0
quit=0
print_defaults_suite=0
fixture=""
app_args=()
while [[ $# -gt 0 ]]; do
    case "$1" in
        --build-only) build_only=1; shift ;;
        --no-build) build=0; shift ;;
        --keep-home) keep_home=1; shift ;;
        --quit) quit=1; shift ;;
        --defaults-suite) print_defaults_suite=1; shift ;;
        --) shift; app_args=("$@"); break ;;
        -h|--help) awk 'NR > 1 && /^#/ { sub(/^# ?/, ""); print; next } NR > 1 { exit }' "$0"; exit 0 ;;
        -*) echo "ui-harness.sh: unknown option: $1" >&2; exit 64 ;;
        *) [[ -z "$fixture" ]] || { echo "ui-harness.sh: one fixture directory only" >&2; exit 64; }
           fixture="$1"; shift ;;
    esac
done

if [[ "$print_defaults_suite" == 1 ]]; then echo "$DEFAULTS_SUITE"; exit 0; fi

# This checkout's harness app only, by its full executable path: another
# worktree's harness is never seen, waited on or quit from here.
APP_BUNDLE_RE="$(printf '%s' "$APP_BUNDLE" | sed 's/[][\.*^$+?(){}|]/\\&/g')"
running() { pgrep -f "^$APP_BUNDLE_RE/Contents/MacOS/Mference( |\$)" || true; }

if [[ "$quit" == 1 ]]; then
    if [[ -z "$(running)" ]]; then echo "ui-harness.sh: not running"; exit 0; fi
    # SIGTERM to this checkout's harness process only (an AppleScript quit
    # goes by bundle ID, which a copied bundle could share). The harness keeps
    # everything in memory, so there is nothing for a slower quit to save.
    for pid in $(running); do kill -TERM "$pid" 2>/dev/null || true; done
    for _ in $(seq 1 30); do
        [[ -z "$(running)" ]] && { echo "ui-harness.sh: quit"; exit 0; }
        sleep 0.5
    done
    echo "ui-harness.sh: still running after 15 s: $(running)" >&2
    exit 1
fi

fixture="${fixture:-$APP_DIR/Fixtures/UIHarness/default}"
[[ -d "$fixture" ]] || { echo "ui-harness.sh: no fixture directory at $fixture" >&2; exit 66; }
fixture="$(cd "$fixture" && pwd -P)"

if [[ -n "$(running)" ]]; then
    echo "ui-harness.sh: a harness app is already running (pid $(running | tr '\n' ' ')); quit it first (--quit)" >&2
    exit 75
fi
# Every checkout's harness has the same bundle ID (one computer-use grant),
# so computer use cannot tell two apart: say which other one is running.
others="$(pgrep -fl "/$APP_NAME\.app/Contents/MacOS/Mference( |\$)" | grep -vF "$APP_BUNDLE/" || true)"
if [[ -n "$others" ]]; then
    echo "ui-harness.sh: another checkout's harness is running; computer use by bundle ID may reach it instead:" >&2
    echo "$others" >&2
fi

# The machine's lock: a build waits while it is held or reserved for a model
# run (bundle.sh's rule).
app_build_allowed() {
    local lock_text="$1"
    if grep -q '^reserved: ' <<<"$lock_text"; then
        return 1
    fi
    if grep -q '^machine lock: free' <<<"$lock_text"; then
        return 0
    fi
    grep -qiE '^ *purpose=((eng|app|a[1-4])( [^ ]+)* build( |$)|.*(eng|app) build( |$))' <<<"$lock_text"
}

if [[ "$build" == 1 ]]; then
    build_cmd=(swift build -j 4 --package-path "$APP_DIR" --product MferenceMac)
    common_dir="$(git -C "$APP_DIR" rev-parse --path-format=absolute --git-common-dir 2>/dev/null || true)"
    lock="${MFERENCE_LOCK:-${common_dir:+$(dirname "$common_dir")/scratch/program/lock.sh}}"
    while [[ "$(pgrep -f '/usr/bin/swift-(build|test) ' | wc -l | tr -d ' ')" -ge 2 ]]; do
        echo "ui-harness.sh: two Swift builds or tests are running; waiting" >&2
        sleep 20
    done
    if [[ -n "$lock" && -x "$lock" ]]; then
        lock_status="$("$lock" status)"
        if ! app_build_allowed "$lock_status"; then
            echo "ui-harness.sh: the machine is held or reserved for a run, not a build; not building now:" >&2
            echo "$lock_status" >&2
            exit 75
        fi
        "$lock" build -- "${build_cmd[@]}"
    else
        echo "ui-harness.sh: no lock.sh found; building directly" >&2
        "${build_cmd[@]}"
    fi
fi

# MFERENCE_UI_HARNESS_BIN_DIR stands in for the build output (the script's tests).
BIN_DIR="${MFERENCE_UI_HARNESS_BIN_DIR:-$(swift build -j 4 --package-path "$APP_DIR" --disable-automatic-resolution --show-bin-path)}"
EXECUTABLE="$BIN_DIR/MferenceMac"
[[ -x "$EXECUTABLE" ]] || { echo "ui-harness.sh: $EXECUTABLE not found; build first" >&2; exit 1; }
[[ "$(basename "$BIN_DIR" | tr "[:upper:]" "[:lower:]")" == debug ]] || { echo "ui-harness.sh: $BIN_DIR is not a debug build" >&2; exit 1; }
# A debug build from before the harness (a stale build with --no-build)
# would run the real services under the harness bundle: it must carry the
# harness (check-no-ui-harness.sh exits 1 when it does).
harness_check=0
"$APP_DIR/Scripts/check-no-ui-harness.sh" "$EXECUTABLE" 2>/dev/null || harness_check=$?
if [[ "$harness_check" != 1 ]]; then
    echo "ui-harness.sh: $EXECUTABLE does not contain the UI harness; rebuild MferenceMac in debug" >&2
    exit 1
fi
[[ -d "$BIN_DIR/Sparkle.framework" ]] || { echo "ui-harness.sh: Sparkle.framework missing from $BIN_DIR" >&2; exit 1; }

STAGING="$OUT_DIR/$APP_NAME.app.staging"
rm -rf "$STAGING"
mkdir -p "$STAGING/Contents/MacOS" "$STAGING/Contents/Resources" "$STAGING/Contents/Frameworks"
cp "$EXECUTABLE" "$STAGING/Contents/MacOS/Mference"
PLIST="$STAGING/Contents/Info.plist"
cp "$RESOURCES_SRC/Info.plist" "$PLIST"
/usr/libexec/PlistBuddy -c "Set :CFBundleIdentifier $BUNDLE_ID" \
    -c "Set :CFBundleName $APP_NAME" -c "Set :CFBundleDisplayName $APP_NAME" "$PLIST"
# Harness mode never installs the Services provider. Do not advertise the
# production selection service from an inert harness bundle.
/usr/libexec/PlistBuddy -c 'Delete :NSServices' "$PLIST" 2>/dev/null || true
/usr/libexec/PlistBuddy -c 'Delete :SUFeedURL' "$PLIST" 2>/dev/null || true
# Opened by LaunchServices (Finder, `open`), the bundle gets the same
# harness environment as the launch below.
/usr/libexec/PlistBuddy -c 'Delete :LSEnvironment' "$PLIST" 2>/dev/null || true
/usr/libexec/PlistBuddy -c 'Add :LSEnvironment dict' \
    -c "Add :LSEnvironment:MFERENCE_UI_HARNESS string $fixture" \
    -c "Add :LSEnvironment:CFFIXED_USER_HOME string $HOME_DIR" \
    -c "Add :LSEnvironment:HOME string $HOME_DIR" \
    -c "Add :LSEnvironment:TMPDIR string $HOME_DIR/tmp/" \
    -c "Add :LSEnvironment:MFERENCE_UI_HARNESS_DEFAULTS string $DEFAULTS_SUITE" "$PLIST"
printf 'APPL????' > "$STAGING/Contents/PkgInfo"
shopt -s nullglob
for resource_bundle in "$BIN_DIR"/*.bundle; do
    case "$(basename "$resource_bundle")" in *Tests*.bundle|*Test.bundle) continue ;; esac
    ditto --norsrc --noextattr "$resource_bundle" "$STAGING/Contents/Resources/$(basename "$resource_bundle")"
done
shopt -u nullglob
[[ -d "$RESOURCES_SRC/Fonts" ]] && ditto --norsrc --noextattr "$RESOURCES_SRC/Fonts" "$STAGING/Contents/Resources/Fonts"
ditto --norsrc --noextattr "$RESOURCES_SRC/Scenery" "$STAGING/Contents/Resources/Scenery"
[[ -d "$RESOURCES_SRC/Skills" ]] && ditto --norsrc --noextattr "$RESOURCES_SRC/Skills" "$STAGING/Contents/Resources/Skills"
cp "$RESOURCES_SRC/AppIcon.icns" "$STAGING/Contents/Resources/AppIcon.icns"
ditto --norsrc --noextattr "$BIN_DIR/Sparkle.framework" "$STAGING/Contents/Frameworks/Sparkle.framework"
if ! otool -l "$STAGING/Contents/MacOS/Mference" | grep -A2 LC_RPATH | grep -q '@executable_path/../Frameworks'; then
    install_name_tool -add_rpath @executable_path/../Frameworks "$STAGING/Contents/MacOS/Mference" 2>/dev/null
fi
xattr -cr "$STAGING"
codesign --force --sign - --timestamp=none "$STAGING/Contents/Frameworks/Sparkle.framework"
codesign --force --sign - --timestamp=none "$STAGING"
# Again, after a build that may have taken minutes: never replace the bundle
# or wipe the home or suite of a harness that started meanwhile (Finder, a second script run).
if [[ -n "$(running)" ]]; then
    echo "ui-harness.sh: a harness app started during the build (pid $(running | tr '\n' ' ')); quit it first (--quit)" >&2
    exit 75
fi
rm -rf "$APP_BUNDLE"
mv "$STAGING" "$APP_BUNDLE"

if [[ "$keep_home" == 0 ]]; then
    rm -rf "$HOME_DIR"
    # This checkout's harness suite only (never the shared bundle domain,
    # never ai.mference.app), so a dark appearance or a finished first run
    # does not leak into the next launch.
    defaults delete "$DEFAULTS_SUITE" >/dev/null 2>&1 || true
fi
mkdir -p "$HOME_DIR/tmp"
if [[ "$build_only" == 1 ]]; then
    echo "ui-harness.sh: built $APP_BUNDLE"
    exit 0
fi
echo "ui-harness.sh: launching $APP_BUNDLE"
echo "ui-harness.sh: fixture $fixture"
echo "ui-harness.sh: home $HOME_DIR"
MFERENCE_UI_HARNESS="$fixture" MFERENCE_UI_HARNESS_DEFAULTS="$DEFAULTS_SUITE" CFFIXED_USER_HOME="$HOME_DIR" HOME="$HOME_DIR" TMPDIR="$HOME_DIR/tmp/" \
    nohup "$APP_BUNDLE/Contents/MacOS/Mference" ${app_args[@]+"${app_args[@]}"} >"$LOG" 2>&1 &
pid=$!
disown "$pid" 2>/dev/null || true
# Up to 60 s: a debug app starts slowly while other builds run.
for _ in $(seq 1 120); do
    grep -q '^ui-harness: fake services' "$LOG" 2>/dev/null && break
    kill -0 "$pid" 2>/dev/null || break
    sleep 0.5
done
if ! kill -0 "$pid" 2>/dev/null; then
    echo "ui-harness.sh: the app exited at launch; log:" >&2
    tail -20 "$LOG" >&2
    exit 1
fi
if ! grep -q '^ui-harness: fake services' "$LOG"; then
    echo "ui-harness.sh: the app did not report harness mode; quitting it. Log:" >&2
    tail -20 "$LOG" >&2
    kill "$pid" 2>/dev/null || true
    exit 1
fi
echo "ui-harness.sh: running (pid $pid). Quit from its menu or with: App/Scripts/ui-harness.sh --quit"
