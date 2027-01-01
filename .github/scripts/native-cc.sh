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

messages=$work/messages.$$
TIMEFORMAT=%3R
seconds=$({ time "${clang}-cache" "$clang" -Rcompile-job-cache "$@" 2>"$messages"; } 2>&1)
status=$?
outcome=plain
while IFS= read -r line; do
  case "$line" in
    *'compile job cache hit for'*) outcome=hit ;;
    *'compile job cache miss for'*) outcome=miss ;;
    *) if [[ "$status" -eq 0 ]]; then printf '%s\n' "$line" >&2; fi ;;
  esac
done <"$messages"
rm -f "$messages"

if [[ "$status" -ne 0 ]]; then
  # An unusable store makes the launcher fail. A real error fails again here.
  log fallback "$seconds"
  exec "$clang" "$@"
fi
log "$outcome" "$seconds"

if [[ "$outcome" == hit && "$checked" == *"|$source|"* ]]; then
  # Compile this one again without the cache. Only debug information, which
  # records the working directory, may differ.
  again=() previous=
  for argument in "$@"; do
    case "$previous" in -o | -MF) argument=$argument.plain ;; esac
    again+=("$argument")
    previous=$argument
  done
  if "$clang" "${again[@]}" &&
     "${clang%/*}/strip" -S -o "$object.plain.code" "$object.plain" &&
     "${clang%/*}/strip" -S -o "$object.cached.code" "$object" &&
     cmp "$object.plain.code" "$object.cached.code" >&2; then
    log checked 0
    rm -f "$object.plain" "$object.plain.code" "$object.cached.code"
  else
    log mismatch 0
    echo "error: the native compilation cache returned a different object for $source" >&2
    rm -f "$object"
    exit 1
  fi
fi
