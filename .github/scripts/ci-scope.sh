#!/usr/bin/env bash
# Decide which CI jobs a change needs. Reads changed paths, one per line, on
# stdin and prints one word:
#
#   docs  every path is documentation; only the Linux docs job runs.
#   site  website, update feed, README assets and their Linux checks,
#         optionally with documentation; Linux only as well.
#   full  anything else. Both Mac jobs run, with the whole root suite.
#
# Documentation counts as docs only when it is Markdown outside the code trees
# and nothing that runs in CI names it or one of its parent directories (the
# source archive check reads docs/GGUF_BENCHMARKS.md and the prompt sets).
# Run it from the repository root so that check can search the tree. Every
# other file under docs/ outside the README assets counts as code.
# An empty list prints "full", so a failed file listing never narrows CI.

set -euo pipefail

# Paths whose files the test job executes or reads. .github is left out: a
# change there is always full, and the docs job runs on every pull request.
reference_roots=(Tests Scripts Sources App/Scripts App/Tests App/Sources Vendor Package.swift)

# True when CI code names the path, or one of its parent directories below the
# top level (docs/ alone is named everywhere and says nothing). A failed search
# counts as a reference, so it can only widen CI.
referenced() {
  local candidate="$1" status
  while :; do
    status=0
    git grep -q -F -e "$candidate" -- "${reference_roots[@]}" 2>/dev/null || status=$?
    if [[ "$status" -ne 1 ]]; then
      return 0
    fi
    [[ "$candidate" == */*/* ]] || return 1
    candidate="${candidate%/*}"
  done
}

scope=docs
seen=0
while IFS= read -r path || [[ -n "$path" ]]; do
  [[ -z "$path" ]] && continue
  seen=1
  case "$path" in
    site/*|README.md|docs/assets/readme/*|Scripts/tests/test_site.py|Scripts/tests/site_navigation.html)
      # The Linux job runs the tour, feed, link and source archive checks.
      if [[ "$scope" == docs ]]; then scope=site; fi
      continue ;;
    Sources/*|Tests/*|Vendor/*|Scripts/*|App/Sources/*|App/Tests/*|App/Scripts/*|OPEN_SOURCE_LICENSES.md)
      ;; # code, also when it is Markdown
    *.md|.github/ISSUE_TEMPLATE/*)
      if ! referenced "$path"; then continue; fi ;;
  esac
  scope=full
  break
done

if [[ "$seen" -eq 0 ]]; then
  scope=full
fi
echo "$scope"
