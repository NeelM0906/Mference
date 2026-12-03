#!/usr/bin/env bash
# Upload a packaged Mference release to GitHub.
#
#   App/Scripts/publish_release_assets.sh <version> <commit> <dir>
#
#   <version>  the release is v<version>
#   <commit>   the full SHA the files in <dir> were built from
#   <dir>      holds Mference.dmg, Mference.dmg.sha256 and RELEASE_NOTES.md
#              (App/Scripts/release.sh writes them and calls this), and
#              optionally RELEASE_TITLE, one line; the title is
#              "Mference <version>" without it; and Mference-<version>.zip,
#              the Sparkle update, which is uploaded with the DMG when it is
#              there
#
# Every check runs before anything is uploaded, so a refusal changes nothing:
#
# No v<version> release yet: <commit> must be on GitHub, and a v<version> tag,
# if one exists already, must point at it (GitHub ignores --target for an
# existing tag). Then it creates the release as a draft, not a pre-release,
# on <commit> and uploads both files.
#
# A draft: GitHub makes its tag only when it is published, so its target is
# moved to <commit>, which must be on GitHub, before any file is uploaded; a
# tag that already exists must point at <commit>. The move comes after every
# check, so a refusal still changes nothing; an upload that fails after it
# leaves the draft on <commit> with the old files or none, and says so.
#
# A published release: its tag must point at <commit>. A release people may
# already be downloading is never given files built from another commit;
# rebuild from the tag's commit, or release a new version. Its Sparkle zip,
# once attached, is never replaced: the live appcast signs those bytes.
#
# Then it replaces both files and the notes, so the SHA-256 and "Built from"
# lines describe the files attached, and reports what keeps the download
# links from serving them, or what the notes do not describe:
#   - a draft or a pre-release: releases/latest, which install.sh, the README
#     and the site use, skips both;
#   - any other file attached to the release.
#
# It never publishes a draft, clears the pre-release flag, deletes a file or
# moves a tag: making a release the one people download is a separate,
# deliberate step (`gh release edit v<version> --draft=false --prerelease=false`).
set -euo pipefail

REPO_SLUG="NeelM0906/Mference"

[[ $# -eq 3 ]] || { echo "usage: publish_release_assets.sh <version> <commit> <dir>" >&2; exit 64; }
version="$1"
commit="$2"
dir="$3"
tag="v$version"
[[ "$commit" =~ ^[0-9a-f]{40}$ ]] || { echo "publish_release_assets.sh: <commit> must be a full SHA, not $commit" >&2; exit 64; }
for file in Mference.dmg Mference.dmg.sha256 RELEASE_NOTES.md; do
    [[ -f "$dir/$file" ]] || { echo "publish_release_assets.sh: $dir/$file is missing" >&2; exit 65; }
done
command -v gh >/dev/null || { echo "publish_release_assets.sh: needs the GitHub CLI (gh)" >&2; exit 65; }
title="Mference $version"
# The Sparkle update, when release.sh built one: uploaded with the DMG.
extra_files=()
kept_zip=0
zip_name="Mference-$version.zip"
[[ ! -f "$dir/$zip_name" ]] || extra_files+=("$dir/$zip_name")
if [[ -f "$dir/RELEASE_TITLE" ]]; then
    IFS= read -r title < "$dir/RELEASE_TITLE" || true
    [[ -n "$title" ]] || { echo "publish_release_assets.sh: $dir/RELEASE_TITLE is empty" >&2; exit 65; }
fi

work="$(mktemp -d "${TMPDIR:-/tmp}/mference-publish.XXXXXX")"
trap 'rm -rf "$work"' EXIT

say() { echo "publish_release_assets.sh: $*"; }
warn() { echo "publish_release_assets.sh: WARNING: $*"; }
refuse() { echo "publish_release_assets.sh: $*; nothing was uploaded" >&2; exit 65; }

# The commit a ref names on GitHub, or nothing when GitHub answers that it
# does not know the ref (HTTP 404 or 422). Any other failure, such as a rate
# limit or a network error, stops the script: it must never pass for "no such
# tag". Call it only as a plain assignment, so that stop takes effect.
remote_commit() {
    local sha
    if sha="$(gh api "repos/$REPO_SLUG/commits/$1" --jq .sha 2>"$work/api.err")"; then
        echo "$sha"
    elif ! grep -qE 'HTTP (404|422)' "$work/api.err"; then
        cat "$work/api.err" >&2
        refuse "could not look up $1 on GitHub"
    fi
}
release_field() { gh release view "$tag" --repo "$REPO_SLUG" --json "$1" --jq ".$1"; }

# Replaces the DMG and its checksum (and the Sparkle zip when there is one);
# on a failure, says what the release may hold now.
moved_note=""
upload_files() {
    gh release upload "$tag" --repo "$REPO_SLUG" --clobber "$dir/Mference.dmg" "$dir/Mference.dmg.sha256" ${extra_files[@]+"${extra_files[@]}"} || {
        echo "publish_release_assets.sh: the upload to $tag failed, after --clobber may have removed the old files: $tag may have no Mference.dmg, or a checksum that does not match it,${moved_note} until you run it again" >&2
        exit 1
    }
}

require_commit_on_github() {
    local found
    found="$(remote_commit "$commit")"
    [[ "$found" == "$commit" ]] \
        || refuse "$commit is not on GitHub; push it first, so the tag $tag can point at the commit these files were built from"
}
require_tag_on_commit_if_any() {
    local tag_commit
    tag_commit="$(remote_commit "$tag")"
    [[ -z "$tag_commit" || "$tag_commit" == "$commit" ]] \
        || refuse "the tag $tag already points at ${tag_commit:0:12}, but these files were built from ${commit:0:12}; build from that commit or release a new version"
}

# 1. Does the release exist? Any failure but "not found" stops here, so an
# expired login or a network error never creates a second release.
view_err="$work/view.err"
if ! is_draft="$(gh release view "$tag" --repo "$REPO_SLUG" --json isDraft --jq .isDraft 2>"$view_err")"; then
    grep -qi "release not found" "$view_err" \
        || { cat "$view_err" >&2; echo "publish_release_assets.sh: could not read release $tag; nothing was uploaded" >&2; exit 65; }

    # 2a. No release yet: a draft on the built commit.
    require_commit_on_github
    require_tag_on_commit_if_any
    gh release create "$tag" --repo "$REPO_SLUG" --draft --target "$commit" \
        --title "$title" --notes-file "$dir/RELEASE_NOTES.md"
    upload_files
    say "created draft release $tag on $commit and uploaded Mference.dmg; publish the draft on GitHub when ready"
    exit 0
fi

# 2b. An existing release: check everything first.
is_prerelease="$(release_field isPrerelease)"
if [[ "$is_draft" == "true" ]]; then
    require_commit_on_github
    require_tag_on_commit_if_any
    # Its own edit, before the upload, so the new files are never attached
    # to a draft on another commit.
    gh release edit "$tag" --repo "$REPO_SLUG" --target "$commit" >/dev/null \
        || refuse "could not move the draft $tag to ${commit:0:12}"
    moved_note=" and the draft now targets ${commit:0:12} while its notes describe the old files,"
else
    tag_commit="$(remote_commit "$tag")"
    tag_shown="${tag_commit:0:12}"
    [[ "$tag_commit" == "$commit" ]] \
        || refuse "$tag is published with its tag on ${tag_shown:-a commit GitHub did not return}, but these files were built from ${commit:0:12}; build from that commit or release a new version"
    # The live appcast signs the zip already published: new bytes under its
    # name would fail every installed copy's update. The DMG is replaced;
    # the zip stays.
    # A failed lookup stops here: it must never pass for "no zip yet".
    if [[ ${#extra_files[@]} -gt 0 ]]; then
        published_assets="$(gh release view "$tag" --repo "$REPO_SLUG" --json assets --jq '.assets[].name' 2>"$work/assets.err")" || {
            cat "$work/assets.err" >&2
            refuse "could not list the files on $tag, so it cannot tell whether its Sparkle zip is published"
        }
        if grep -qxF "$zip_name" <<<"$published_assets"; then
            extra_files=()
            kept_zip=1
        fi
    fi
fi

# 3. Replace the files and the notes. GitHub cannot swap a file in place:
# --clobber removes the old one first, so the download link is briefly gone.
upload_files
gh release edit "$tag" --repo "$REPO_SLUG" --title "$title" --notes-file "$dir/RELEASE_NOTES.md" >/dev/null || {
    echo "publish_release_assets.sh: the files on $tag are new, but its notes still describe the old files: run it again, or set the notes from $dir/RELEASE_NOTES.md" >&2
    exit 1
}
say "replaced Mference.dmg, its checksum and the notes on $tag"
if [[ "$kept_zip" == 1 ]]; then
    warn "kept the published $zip_name: installed copies check it against the live appcast's signature, so it is never replaced; this build's zip does not match that appcast, so do not run --install-appcast for it"
fi

# 4. Report what keeps the links from serving them.
if [[ "$is_draft" == "true" ]]; then
    warn "$tag is a draft: releases/latest does not serve it, so install.sh and the Download links get the newest published release (or 404 when it has no Mference.dmg) until it is published"
fi
if [[ "$is_prerelease" == "true" ]]; then
    warn "$tag is a pre-release: releases/latest skips it, so install.sh and the Download links get the newest published release (or 404 when it has no Mference.dmg) until \`gh release edit $tag --prerelease=false\`"
fi
while IFS= read -r asset; do
    case "$asset" in
        ''|Mference.dmg|Mference.dmg.sha256) ;;
        # Uploaded now, so it matches; otherwise an older build's.
        "$zip_name") [[ ${#extra_files[@]} -eq 0 && "$kept_zip" == 0 ]] || continue
            warn "$tag also has $asset attached from an earlier build, and no Sparkle zip was uploaded with this DMG; remove it with \`gh release delete-asset $tag $asset\` or upload this build's" ;;
        *) warn "$tag also has $asset attached, which the notes do not describe; remove it with \`gh release delete-asset $tag $asset\` if it is stale" ;;
    esac
done < <(gh release view "$tag" --repo "$REPO_SLUG" --json assets --jq '.assets[].name')
