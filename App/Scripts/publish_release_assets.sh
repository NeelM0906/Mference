#!/usr/bin/env bash
# Upload a packaged Mference release to GitHub.
#
#   App/Scripts/publish_release_assets.sh <version> <commit> <dir>
#
#   <version>  the release is v<version>
#   <commit>   the full SHA the files in <dir> were built from
#   <dir>      holds Mference.dmg, Mference.dmg.sha256 and RELEASE_NOTES.md
#              (App/Scripts/release_unsigned.sh writes them and calls this)
#
# No v<version> release yet: creates it as a draft, not a pre-release, with
# its tag on <commit>, which must already be on GitHub, then uploads both
# files.
#
# A v<version> release exists: replaces both files and the notes, so the
# SHA-256 and "Built from" lines always describe the files attached, then
# reports anything that keeps the download links from serving them:
#   - a draft or a pre-release: releases/latest, which install.sh, the
#     README and the site use, skips both;
#   - a tag on another commit than <commit>.
#
# It never publishes a draft, clears the pre-release flag or moves a tag:
# making a release the one people download is a separate, deliberate step
# (`gh release edit v<version> --draft=false --prerelease=false`).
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

say() { echo "publish_release_assets.sh: $*"; }
warn() { echo "publish_release_assets.sh: WARNING: $*"; }

if ! is_draft="$(gh release view "$tag" --repo "$REPO_SLUG" --json isDraft --jq .isDraft 2>/dev/null)"; then
    gh api "repos/$REPO_SLUG/commits/$commit" --jq .sha >/dev/null 2>&1 || {
        echo "publish_release_assets.sh: $commit is not on GitHub; push it first, so the tag $tag points at the commit these files were built from" >&2
        exit 65
    }
    gh release create "$tag" --repo "$REPO_SLUG" --draft --target "$commit" \
        --title "Mference $version (unsigned preview)" --notes-file "$dir/RELEASE_NOTES.md"
    gh release upload "$tag" --repo "$REPO_SLUG" --clobber "$dir/Mference.dmg" "$dir/Mference.dmg.sha256"
    say "created draft release $tag on $commit and uploaded Mference.dmg; publish the draft on GitHub when ready"
    exit 0
fi

gh release upload "$tag" --repo "$REPO_SLUG" --clobber "$dir/Mference.dmg" "$dir/Mference.dmg.sha256"
gh release edit "$tag" --repo "$REPO_SLUG" --notes-file "$dir/RELEASE_NOTES.md" >/dev/null
say "replaced Mference.dmg, its checksum and the notes on $tag"

is_prerelease="$(gh release view "$tag" --repo "$REPO_SLUG" --json isPrerelease --jq .isPrerelease)"
tag_commit="$(gh api "repos/$REPO_SLUG/commits/$tag" --jq .sha 2>/dev/null || echo unknown)"
if [[ "$is_draft" == "true" ]]; then
    warn "$tag is a draft: releases/latest does not serve it, so install.sh and the Download links answer 404 until it is published"
fi
if [[ "$is_prerelease" == "true" ]]; then
    warn "$tag is a pre-release: releases/latest skips it, so install.sh and the Download links answer 404 (or serve an older release) until \`gh release edit $tag --prerelease=false\`"
fi
if [[ "$tag_commit" != "$commit" ]]; then
    warn "the tag $tag points at ${tag_commit:0:12}, but these files were built from ${commit:0:12}"
fi
