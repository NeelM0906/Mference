#!/bin/bash
# The C compiler of CI's debug builds (docs/CI.md). native_cache.py installs
# this with a settings file beside it and SwiftPM runs it as CC. C++ files go
# through clang-cache, the compilation cache that ships with Xcode. Everything
# else, and anything the cache cannot do, is plain clang.
#
# SwiftPM's newer build system clears the environment, so nothing is read from it.
. "${BASH_SOURCE[0]%/*}/settings" # clang, work, checked and the store's location

compiles= cacheable= source= object= previous=
for argument in "$@"; do
  case "$argument" in
    -c) compiles=1 ;;
    *.cpp | *.cc | *.cxx) source=$argument cacheable=1 ;;
    *.c | *.m | *.mm | *.S) source=$argument ;;
  esac
  if [[ "$previous" == -o ]]; then object=$argument; fi
  previous=$argument
done

log() { printf '%s\t%s\t%s\n' "$1" "$2" "$source" >>"$work/log"; }

if [[ -z "$compiles" || -z "$cacheable" || -z "$object" ]]; then
  if [[ -n "$compiles" && -n "$source" ]]; then log plain 0; fi
  exec "$clang" "$@"
fi

# Everything this writes besides the build's own files goes here.
temporary=$work/compile.$$
messages=$temporary/messages
trap 'rm -rf "$temporary"' EXIT
mkdir -p "$temporary"
TIMEFORMAT=%3R
seconds=$({ time "${clang}-cache" "$clang" -Rcompile-job-cache "$@" 2>"$messages"; } 2>&1)
status=$?
outcome= diagnostics=()
while IFS= read -r line; do
  case "$line" in
    *'compile job cache hit for'*) outcome=hit ;;
    *'compile job cache miss for'*) outcome=miss ;;
    'warning: caching disabled because '* | 'remark: compile job cache skipped for '*)
      outcome=plain ;;
    *) diagnostics+=("$line") ;;
  esac
done <"$messages"

if [[ "$status" -ne 0 || -z "$outcome" || ! -f "$object" ]]; then
  # The cache failed, or the code has an error and fails here too. With some
  # damaged stores the launcher exits with 0 but writes no object, and then it
  # reports neither a hit nor a miss.
  "$clang" "$@" || { status=$?; log failed 0; exit "$status"; }
  log fallback "$seconds"
  echo "warning: clang-cache failed ($status) for $source: $(grep -am1 'error: ' "$messages")" >&2
  exit 0
fi
# Only replay diagnostics from the compilation that supplied the object.
if [[ ${#diagnostics[@]} -gt 0 ]]; then printf '%s\n' "${diagnostics[@]}" >&2; fi
log "$outcome" "$seconds"

if [[ "$outcome" == hit && "$checked" == *"|$source|"* ]]; then
  # Compile this one again without the cache. Only debug information, which
  # records the working directory, may differ.
  again=() previous=
  for argument in "$@"; do
    case "$previous" in
      -o | -MF | --serialize-diagnostics | -index-store-path) argument=$temporary/$previous ;;
    esac
    again+=("$argument")
    previous=$argument
  done
  if "$clang" "${again[@]}" &&
     "${clang%/*}/strip" -S -o "$temporary/plain" "$temporary/-o" &&
     "${clang%/*}/strip" -S -o "$temporary/cached" "$object" &&
     cmp "$temporary/plain" "$temporary/cached" >&2; then
    log checked 0
  else
    status=$?
    log mismatch 0
    echo "error: the native compilation cache returned a different object for $source" >&2
    rm -f "$object"
    exit "$status"
  fi
fi
