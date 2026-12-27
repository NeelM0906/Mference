#!/usr/bin/env bash
# Assemble App/build/Mference.app from the SwiftPM release build (spec 4.2).
#
#   App/Scripts/bundle.sh [--no-build] [--developer-id] [--copy-to DIR]
#   Set MFERENCE_METAL_TOOLS to the Metal toolchain's usr/bin directory
#   for a verified ahead-of-time build. Source kernels remain available.
#
# 1. Builds `MferenceMac` in release with -j 4 (skipped with --no-build),
#    directly. With MFERENCE_LOCK set to a lock.sh it builds only while that
#    lock is free and unreserved or held for a build (exit 75 otherwise),
#    through `lock.sh build` (exit 3 while the quiet flag is set).
# 2. Lays out the bundle:
#      Contents/MacOS/Mference                 the MferenceMac executable
#      Contents/Info.plist, PkgInfo            from App/Resources/Info.plist
#      Contents/Resources/*.bundle             every SwiftPM resource bundle the
#                                              build produced (Mference_Mference
#                                              with the .metal sources,
#                                              Mference_LlamaCpp with the
#                                              ggml-metal kernels, swift-
#                                              transformers', ...), test bundles
#                                              excluded
#      Contents/Resources/Fonts                App/Resources/Fonts (Geist, OFL)
#      Contents/Resources/AppIcon.icns         App/Resources/AppIcon.icns (the
#                                              Dock icon and the in-app mark)
#      Contents/Resources/SearXNG              App/Resources/SearXNG (see hook)
#      Contents/Frameworks/Sparkle.framework   the in-app updater SwiftPM built
#                                              next to the executable (pinned in
#                                              Package.swift), without
#                                              Downloader.xpc, which only
#                                              sandboxed apps use; the executable
#                                              gets the
#                                              @executable_path/../Frameworks
#                                              rpath
#    Only --developer-id builds keep SUFeedURL in Info.plist: a build from
#    source never offers to replace itself with a downloaded release.
# 3. Signs inside out, never --deep: SearXNG's Mach-O files, then
#    Sparkle.framework (Installer.xpc, Autoupdate, Updater.app, the
#    framework), then the app with App/Resources/Mference.entitlements (no
#    App Sandbox). Verifies the signature, and runs `Mference --verify-bundle`,
#    which loads both engine resource bundles the way their `Bundle.module`
#    accessors do and checks their files, and checks that Sparkle.framework
#    is there, validly signed and by the app's team. The signing identity (P4, as changed 2026-11-19):
#      - MFERENCE_SIGN_IDENTITY when set ("-" forces ad hoc);
#      - else the first identity `security find-identity -p codesigning`
#        lists whose name starts with "Mference Local Signing" (any case,
#        trailing punctuation ignored), used by its SHA-1: a self-signed certificate the maintainer
#        creates in their login keychain, so the designated requirement is
#        certificate-based and TCC grants (Full Disk Access, Calendar, ...)
#        survive rebuilds;
#      - else ad hoc, with a notice (grants may not survive a rebuild).
#    With --developer-id (release builds, App/Scripts/release.sh): the
#    "Developer ID Application" identity instead, MFERENCE_SIGN_IDENTITY
#    when set, else the first one for Mference's team (exit 78 when there is
#    none). Everything is then signed with the hardened runtime and a secure
#    timestamp, which notarization requires, and the bundled Python is run
#    once to check that its native modules load and cffi callbacks work
#    under the hardened runtime.
#    The identity and the designated requirement are printed to the log.
#    bundle.sh never creates or trusts a certificate.
# 4. With --copy-to DIR: copies the app to DIR/Mference.app (refusing while a
#    process runs from there or the signing identity would break Mference's
#    permissions) and writes DIR/COMMIT with the source commit. Development
#    builds have a separate bundle ID and cannot replace the signed Mference app.
#
# SearXNG hook (team U3): when U3's App/Scripts/searxng/prepare.sh exists,
# bundle.sh runs `prepare.sh --offline`, which builds the relocatable runtime
# into App/Resources/SearXNG/runtime from the already-verified download cache
# only. bundle.sh never downloads: if the cache is missing it stops and says
# to run `App/Scripts/searxng/prepare.sh --fetch` once (pinned, SHA-256-checked
# downloads, decision P10). It copies the runtime, settings, licence
# texts and notices from App/Resources/SearXNG (ditto,
# so symlinks and modes survive) to Contents/Resources/SearXNG and signs every
# Mach-O file inside it with the same identity before sealing the app, so nothing else is
# needed here. Keep large or downloaded payloads gitignored inside that
# directory and record their URL and SHA-256 next to them.
set -euo pipefail

APP_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
OUT_DIR="$APP_DIR/build"
APP_BUNDLE="$OUT_DIR/Mference.app"
RESOURCES_SRC="$APP_DIR/Resources"

build=1
copy_to=""
developer_id=0
while [[ $# -gt 0 ]]; do
    case "$1" in
        --no-build) build=0; shift ;;
        --developer-id) developer_id=1; shift ;;
        --copy-to)
            [[ $# -ge 2 && -n "$2" ]] || { echo "bundle.sh: --copy-to needs a directory" >&2; exit 64; }
            copy_to="$2"; shift 2 ;;
        -h|--help) awk 'NR > 1 && /^#/ { sub(/^# ?/, ""); print; next } NR > 1 { exit }' "$0"; exit 0 ;;
        *) echo "bundle.sh: unknown argument: $1" >&2; exit 64 ;;
    esac
done

# Reject an incompatible destination before starting a build, and check
# again against the staged signature just before switching copies.
check_copy_target() {
    local target="$1" incoming="${2:-}" existing_id previous
    [[ -e "$target" ]] || return 0
    existing_id="$(/usr/libexec/PlistBuddy -c 'Print :CFBundleIdentifier' "$target/Contents/Info.plist")" || return 78
    if [[ "$developer_id" != 1 ]]; then
        [[ "$existing_id" == ai.mference.app.dev ]] && return 0
        echo "bundle.sh: a development build cannot replace $target. Use --developer-id for Mference." >&2
        return 78
    fi
    previous="$(codesign -d -r- "$target" 2>&1 | sed -n 's/^designated => //p')" || previous=""
    if [[ "$existing_id" == ai.mference.app && -n "$previous" ]]; then
        [[ -z "$incoming" ]] && return 0
        codesign --verify --strict -R="$previous" "$incoming" && return 0
    fi
    echo "bundle.sh: incompatible signing identity. Keeping $target and its permissions." >&2
    return 78
}
if [[ -n "$copy_to" ]]; then
    check_copy_target "$copy_to/Mference.app"
fi

# Signing identity (see the header). Decided before anything is built.
LOCAL_IDENTITY="Mference Local Signing"
# The first code-signing identity whose name starts with LOCAL_IDENTITY,
# ignoring case and trailing punctuation or spaces (so "Mference Local
# signing." matches), as its SHA-1 (unambiguous for codesign). Reads
# `security find-identity -p codesigning` lines: `  1) <SHA-1> "<name>" ...`.
find_local_identity() {
    awk -v want="$(tr '[:upper:]' '[:lower:]' <<<"$LOCAL_IDENTITY")" '
        match($0, /"[^"]*"/) {
            name = tolower(substr($0, RSTART + 1, RLENGTH - 2))
            sub(/[[:space:][:punct:]]+$/, "", name)
            if (index(name, want) == 1) { print $2; exit }
        }'
}
SIGN_IDENTITY="${MFERENCE_SIGN_IDENTITY:-}"
# Flags for every codesign call: development builds skip the timestamp
# server; Developer ID builds need the hardened runtime and a secure
# timestamp for notarization.
SIGN_FLAGS=(--timestamp=none)
if [[ "$developer_id" == 1 ]]; then
    if [[ -z "$SIGN_IDENTITY" ]]; then
        # `  1) <SHA-1> "Developer ID Application: Name (TEAMID)"`
        SIGN_IDENTITY="$(security find-identity -v -p codesigning 2>/dev/null \
            | awk '/"Developer ID Application: .*\(WJG99LR2KK\)"/ && !found { print $2; found=1 }')"
    fi
    if [[ -z "$SIGN_IDENTITY" || "$SIGN_IDENTITY" == "-" ]]; then
        echo "bundle.sh: --developer-id: no \"Developer ID Application\" identity in the keychain." >&2
        echo "bundle.sh: create one in Xcode > Settings > Accounts > Manage Certificates, then run again." >&2
        exit 78
    fi
    SIGN_FLAGS=(--options runtime --timestamp)
elif [[ -z "$SIGN_IDENTITY" ]]; then
    LOCAL_SHA="$(security find-identity -p codesigning 2>/dev/null | find_local_identity || true)"
    if [[ -n "$LOCAL_SHA" ]]; then
        SIGN_IDENTITY="$LOCAL_SHA"
    else
        SIGN_IDENTITY="-"
        echo "bundle.sh: notice: no \"$LOCAL_IDENTITY\" code-signing identity in the keychain; signing ad hoc," >&2
        echo "bundle.sh: notice: so macOS may ask again for Full Disk Access, Calendar and the rest after a rebuild." >&2
    fi
fi
echo "bundle.sh: signing identity: $([[ "$SIGN_IDENTITY" == "-" ]] && echo "ad hoc" || echo "$SIGN_IDENTITY")"

# App builds run without the machine lock (TEAM_RULES "GO PARALLEL",
# 2026-11-18). Set MFERENCE_LOCK to a lock.sh to build under its rules
# instead (free lock or a build hold, never with the quiet flag set).
# App builds share the machine only with a free, unreserved lock or a build
# hold (TEAM_RULES update 2026-11-18 ~21:00Z). A build hold's purpose starts
# with its workstream (eng, app, a1-a4) and has "build" as a word, or says
# "eng build" / "app build"; "post-build smoke" and other model runs do not
# count. Plain patterns only (BSD grep has no \b).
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
    build_cmd=(swift build -c release -j 4 --package-path "$APP_DIR" --product MferenceMac)
    if [[ -n "${MFERENCE_LOCK:-}" ]]; then
        lock_status="$("$MFERENCE_LOCK" status)"
        if ! app_build_allowed "$lock_status"; then
            echo "bundle.sh: the machine is held or reserved for a run, not a build; not building now:" >&2
            echo "$lock_status" >&2
            exit 75
        fi
        "$MFERENCE_LOCK" build -- "${build_cmd[@]}"
    else
        "${build_cmd[@]}"
    fi
fi

BIN_DIR="$(swift build -c release --package-path "$APP_DIR" --disable-automatic-resolution --show-bin-path)"
EXECUTABLE="$BIN_DIR/MferenceMac"
[[ -x "$EXECUTABLE" ]] || { echo "bundle.sh: $EXECUTABLE not found; build first" >&2; exit 1; }
# The UI harness (fake services, App/docs/UI_HARNESS.md) is debug-only: a
# release executable that names its switch or its types is refused, and so
# is one the check cannot read.
if ! "$APP_DIR/Scripts/check-no-ui-harness.sh" "$EXECUTABLE"; then
    echo "bundle.sh: $EXECUTABLE failed the UI harness check; build release (-c release)" >&2
    exit 1
fi
for required in Mference_Mference Mference_LlamaCpp; do
    [[ -d "$BIN_DIR/$required.bundle" ]] || { echo "bundle.sh: $BIN_DIR/$required.bundle not found" >&2; exit 1; }
done
# The executable loads Sparkle at launch (@rpath/Sparkle.framework): no
# bundle without it.
SPARKLE_SRC="$BIN_DIR/Sparkle.framework"
[[ -d "$SPARKLE_SRC" ]] || { echo "bundle.sh: $SPARKLE_SRC not found; build first" >&2; exit 1; }

# SearXNG (U3): prepare.sh builds App/Resources/SearXNG/runtime from its
# hash-verified cache only (--offline, also its default). It never downloads
# here: a missing or mismatched cache exits non-zero with the fix
# (`App/Scripts/searxng/prepare.sh --fetch`), and bundle.sh stops.
SEARXNG_PREPARE="$APP_DIR/Scripts/searxng/prepare.sh"
# The call is exactly U3's (notes/chat.md "bundle.sh and SearXNG"): offline,
# also the script's default, spelled out.
if [[ -x "$SEARXNG_PREPARE" ]]; then
    if ! "$SEARXNG_PREPARE" --offline; then
        echo "bundle.sh: SearXNG is not prepared; see the line above (run its --fetch once), then bundle again." >&2
        exit 1
    fi
else
    echo "bundle.sh: App/Scripts/searxng/prepare.sh is not in this checkout: Mference.app ships without web search." >&2
fi
if [[ ! -x "$RESOURCES_SRC/SearXNG/runtime/python/bin/python3" ]]; then
    echo "bundle.sh: no SearXNG runtime under App/Resources/SearXNG/runtime: Mference.app ships without web search." >&2
fi

STAGING="$OUT_DIR/Mference.app.staging"
rm -rf "$STAGING"
mkdir -p "$STAGING/Contents/MacOS" "$STAGING/Contents/Resources"

cp "$EXECUTABLE" "$STAGING/Contents/MacOS/Mference"
# Drop paths to local object files only from the shipping copy. The build
# products and dSYM stay available for crash symbolication.
/usr/bin/xcrun strip -S "$STAGING/Contents/MacOS/Mference"
cp "$RESOURCES_SRC/Info.plist" "$STAGING/Contents/Info.plist"
# Update checks belong to signed releases only (see the header).
if [[ "$developer_id" != 1 ]]; then
    # A local or ad hoc signature must never claim Mference's privacy grants.
    /usr/libexec/PlistBuddy -c 'Set :CFBundleIdentifier ai.mference.app.dev' "$STAGING/Contents/Info.plist"
    /usr/libexec/PlistBuddy -c 'Delete :SUFeedURL' "$STAGING/Contents/Info.plist" 2>/dev/null || true
fi
printf 'APPL????' > "$STAGING/Contents/PkgInfo"

shopt -s nullglob
for resource_bundle in "$BIN_DIR"/*.bundle; do
    case "$(basename "$resource_bundle")" in
        *Tests*.bundle|*Test.bundle) continue ;;
    esac
    ditto --norsrc --noextattr "$resource_bundle" "$STAGING/Contents/Resources/$(basename "$resource_bundle")"
done
shopt -u nullglob

if [[ -n "${MFERENCE_METAL_TOOLS:-}" ]]; then
    metal_resources="$STAGING/Contents/Resources/Mference_LlamaCpp.bundle/Contents/Resources"
    echo "==> Building and verifying the staged Metal libraries"
    python3 -B "$APP_DIR/Scripts/compile_metal.py" --tools "$MFERENCE_METAL_TOOLS" "$metal_resources"
    xcrun swift "$APP_DIR/Scripts/VerifyMetalLibrary.swift" "$metal_resources"
fi

if [[ -d "$RESOURCES_SRC/Fonts" ]]; then
    ditto --norsrc --noextattr "$RESOURCES_SRC/Fonts" "$STAGING/Contents/Resources/Fonts"
fi

# Native day and night illustrations.
ditto --norsrc --noextattr "$RESOURCES_SRC/Scenery" "$STAGING/Contents/Resources/Scenery"

# The app icon (CFBundleIconFile), built from docs/assets/mference-app-icon.png.
cp "$RESOURCES_SRC/AppIcon.icns" "$STAGING/Contents/Resources/AppIcon.icns"

# Seal the engine's model pins and redistribution notices into both the
# standalone app and app-only updates. Only the offline DMG carries weights.
python3 -B "$APP_DIR/Scripts/offline_installer.py" prepare "$STAGING/Contents/Resources"

# SearXNG hook (U3), see the header.
if [[ -d "$RESOURCES_SRC/SearXNG" ]]; then
    mkdir -p "$STAGING/Contents/Resources/SearXNG"
    for item in runtime licenses settings.yml SOURCES.md OPEN_SOURCE_LICENSES.md; do
        [[ -e "$RESOURCES_SRC/SearXNG/$item" ]] || continue
        ditto --norsrc --noextattr "$RESOURCES_SRC/SearXNG/$item" "$STAGING/Contents/Resources/SearXNG/$item"
    done
    signed_modules=()
    while IFS= read -r -d '' candidate; do
        if [[ "$(file -b "$candidate")" == *Mach-O* ]]; then
            codesign --force --sign "$SIGN_IDENTITY" "${SIGN_FLAGS[@]}" "$candidate"
            case "$candidate" in
                */python/lib/python3.*/site-packages/*.so) signed_modules+=("$candidate") ;;
            esac
        fi
    done < <(find "$STAGING/Contents/Resources/SearXNG" -type f -print0)
    # A signature changes the bytes recorded by the wheel installer.
    if (( ${#signed_modules[@]} )); then
        python3 -B "$APP_DIR/Scripts/searxng/stage_python.py" --signed-records "$STAGING" "${signed_modules[@]}"
    fi
fi

# Sparkle (App/docs/UPDATES.md section 1): copied with its symlinks, then
# signed inside out with the app's identity and flags (the hardened runtime
# and a secure timestamp under --developer-id). Downloader.xpc is only for
# sandboxed apps, and this app is not sandboxed.
FRAMEWORKS="$STAGING/Contents/Frameworks"
mkdir -p "$FRAMEWORKS"
ditto --norsrc --noextattr "$SPARKLE_SRC" "$FRAMEWORKS/Sparkle.framework"
SPARKLE="$FRAMEWORKS/Sparkle.framework"
SPARKLE_VERSION="$SPARKLE/Versions/$(readlink "$SPARKLE/Versions/Current")"
rm -rf "$SPARKLE_VERSION/XPCServices/Downloader.xpc"
for nested in "$SPARKLE_VERSION/XPCServices/Installer.xpc" "$SPARKLE_VERSION/Autoupdate" "$SPARKLE_VERSION/Updater.app"; do
    [[ -e "$nested" ]] || { echo "bundle.sh: $nested is missing from the Sparkle build" >&2; exit 1; }
    codesign --force --sign "$SIGN_IDENTITY" "${SIGN_FLAGS[@]}" "$nested"
done
codesign --force --sign "$SIGN_IDENTITY" "${SIGN_FLAGS[@]}" "$SPARKLE"
# SwiftPM links the executable with an @loader_path rpath only; in the app
# the framework sits in Contents/Frameworks. (The app is signed again below.)
if ! otool -l "$STAGING/Contents/MacOS/Mference" | grep -A2 LC_RPATH | grep -q '@executable_path/../Frameworks'; then
    # (Its only output is the warning that the linker's signature is now stale.)
    install_name_tool -add_rpath @executable_path/../Frameworks "$STAGING/Contents/MacOS/Mference" 2>/dev/null \
        || { echo "bundle.sh: could not add the Frameworks rpath to the executable" >&2; exit 1; }
fi

# Extended attributes (quarantine, Finder info) break the seal.
if [[ "$developer_id" == 1 ]]; then
    python3 -B "$APP_DIR/Scripts/offline_installer.py" check-paths "$STAGING"
fi
xattr -cr "$STAGING"
codesign --force --sign "$SIGN_IDENTITY" "${SIGN_FLAGS[@]}" \
    --entitlements "$RESOURCES_SRC/Mference.entitlements" \
    "$STAGING"
codesign --verify --strict --verbose=1 "$STAGING"
codesign --verify --strict --verbose=1 "$SPARKLE"
if [[ "$developer_id" == 1 ]]; then
    # Also applies to release.sh and explicit MFERENCE_SIGN_IDENTITY overrides.
    # Match Mference across certificate renewals without pinning a single leaf.
    mference_requirement='identifier "ai.mference.app" and anchor apple generic and certificate 1[field.1.2.840.113635.100.6.2.6] exists and certificate leaf[field.1.2.840.113635.100.6.1.13] exists and certificate leaf[subject.OU] = WJG99LR2KK'
    codesign --verify --strict -R="$mference_requirement" "$STAGING" || {
        echo "bundle.sh: refusing a release outside Mference’s Developer ID team." >&2
        exit 78
    }
fi
# The designated requirement TCC keys grants on: certificate-based with the
# local identity, a cdhash when ad hoc.
# (Ad hoc prints it as a comment: "# designated => cdhash ...".)
echo "bundle.sh: designated requirement: $(codesign -dr - "$STAGING" 2>&1 | sed -n 's/^#* *designated => //p')"

rm -rf "$APP_BUNDLE"
mv "$STAGING" "$APP_BUNDLE"

"$APP_BUNDLE/Contents/MacOS/Mference" --verify-bundle

# The bundled Python, signed as it ships: its native modules must pass
# library validation and cffi must still make callbacks (executable memory)
# under the hardened runtime. Isolated, no bytecode written, no network.
BUNDLED_PYTHON="$APP_BUNDLE/Contents/Resources/SearXNG/runtime/python/bin/python3"
if [[ -x "$BUNDLED_PYTHON" ]]; then
    if ! "$BUNDLED_PYTHON" -I -B -c '
import _cffi_backend, cffi, curl_cffi, lxml.etree, markupsafe, msgspec, yaml
ffi = cffi.FFI()
assert ffi.callback("int(int)", lambda x: x + 1)(41) == 42
'; then
        echo "bundle.sh: the bundled Python fails as signed; see the error above" >&2
        exit 1
    fi
    echo "bundle.sh: bundled Python loads its native modules as signed"
fi

# The engine finds its resource bundles through SwiftPM's generated
# accessors: Swift `Bundle.module` (Mference) and the Objective-C
# SWIFTPM_MODULE_BUNDLE that ggml-metal uses (LlamaCpp). Older toolchains
# search `resourceURL` (Contents/Resources); newer ones search `bundleURL`
# (the app root — where a signed bundle may not place content, so the
# call sites check Contents/Resources explicitly first). Check that this
# toolchain's accessors search inside the app bundle at all rather than
# only a build-directory path that does not exist on a clean machine.
check_accessor() {
    local pattern="$1" name="$2" needle="$3" found=0 file
    while IFS= read -r -d '' file; do
        found=1
        if ! grep -qE "$needle" "$file"; then
            echo "bundle.sh: $file does not search $needle; the moved app would not find its resources" >&2
            exit 1
        fi
    done < <(find "$APP_DIR/.build" -ipath "*release*" -path "$pattern" -name "$name" -print0 2>/dev/null)
    if [[ "$found" == 0 ]]; then
        echo "bundle.sh: no release resource accessor matching $pattern to check" >&2
        exit 1
    fi
}
# Objective-C message syntax (`[NSBundle mainBundle] resourceURL]`) or the
# dot syntax newer Xcode toolchains generate (`NSBundle.mainBundle.resourceURL`).
check_accessor '*LlamaCpp*' 'resource_bundle_accessor.m' 'mainBundle(\] |\.)(bundleURL|resourceURL)'
check_accessor '*/Mference.*' 'resource_bundle_accessor.swift' 'Bundle\.main\.(bundleURL|resourceURL)'

# Placement check: the required bundles must sit in Contents/Resources,
# the only sealed location a packaged app can load them from.
for required in Mference_Mference Mference_LlamaCpp; do
    if [[ ! -d "$APP_BUNDLE/Contents/Resources/$required.bundle" ]]; then
        echo "bundle.sh: $required.bundle is missing from Contents/Resources" >&2
        exit 1
    fi
done

# Moved-app check: a copy outside the build tree still finds every bundle.
MOVED_DIR="$(mktemp -d)"
ditto "$APP_BUNDLE" "$MOVED_DIR/Mference.app"
"$MOVED_DIR/Mference.app/Contents/MacOS/Mference" --verify-bundle
rm -rf "${MOVED_DIR:?}"

echo "bundle.sh: $APP_BUNDLE"

if [[ -n "$copy_to" ]]; then
    mkdir -p "$copy_to"
    # Canonical spellings, so "dir/", "dir//" or a symlinked path cannot slip
    # past the running-app check: the logical path (as a launch from Finder or
    # a shell would show it) and the physical one (symlinks resolved).
    copy_to_logical="$(cd "$copy_to" && pwd)"
    copy_to_physical="$(cd "$copy_to" && pwd -P)"
    for candidate in "$copy_to_logical" "$copy_to_physical"; do
        if pgrep -f "$candidate/Mference.app/Contents/MacOS/" >/dev/null; then
            echo "bundle.sh: $candidate/Mference.app is running; not replacing it (quit it, then run bundle.sh --no-build --copy-to again)" >&2
            exit 75
        fi
    done
    copy_to="$copy_to_physical"
    target="$copy_to/Mference.app"
    rm -rf "${target:?}.incoming"
    ditto "$APP_BUNDLE" "$target.incoming"
    codesign --verify --strict "$target.incoming"
    check_copy_target "$target" "$target.incoming" || {
        rm -rf "${target:?}.incoming"
        exit 78
    }
    rm -rf "${target:?}"
    mv "$target.incoming" "$target"
    {
        echo "commit=$(git -C "$APP_DIR" rev-parse HEAD)"
        # The whole repository: App links the engine from the repository root.
        echo "dirty=$([[ -z "$(git -C "$APP_DIR" status --porcelain 2>/dev/null)" ]] && echo no || echo yes)"
        echo "built_utc=$(date -u +%Y-%m-%dT%H:%M:%SZ)"
        echo "identity=$([[ "$SIGN_IDENTITY" == "-" ]] && echo "ad hoc" || echo "$SIGN_IDENTITY")"
    } > "$copy_to/COMMIT"
    echo "bundle.sh: copied to $target ($(sed -n 's/^commit=//p' "$copy_to/COMMIT" | cut -c1-8))"
fi
