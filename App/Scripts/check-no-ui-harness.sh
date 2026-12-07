#!/usr/bin/env bash
# check-no-ui-harness.sh <executable>
#
# Exit 0 when the executable carries none of the debug-only UI harness
# (App/docs/UI_HARNESS.md): neither its MFERENCE_UI_HARNESS switch nor its
# UIHarness types. Exit 1 when it does, 2 when the executable cannot be read.
# Fails closed: `strings` writes to a file before the search, so an early
# match cannot end the pipeline with SIGPIPE and read as clean.
set -euo pipefail

[[ $# -eq 1 ]] || { echo "usage: check-no-ui-harness.sh <executable>" >&2; exit 2; }
exe="$1"
[[ -f "$exe" && -r "$exe" ]] || { echo "check-no-ui-harness.sh: cannot read $exe" >&2; exit 2; }
listing="$(mktemp -t check-no-ui-harness)"
trap 'rm -f "$listing"' EXIT
strings -a "$exe" >"$listing" || { echo "check-no-ui-harness.sh: strings failed on $exe" >&2; exit 2; }
[[ -s "$listing" ]] || { echo "check-no-ui-harness.sh: no strings in $exe" >&2; exit 2; }
status=0
grep -qE 'MFERENCE_UI_HARNESS|UIHarness' "$listing" || status=$?
case "$status" in
    0) echo "check-no-ui-harness.sh: $exe contains the debug-only UI harness" >&2; exit 1 ;;
    1) exit 0 ;;
    *) echo "check-no-ui-harness.sh: search failed on $exe" >&2; exit 2 ;;
esac
