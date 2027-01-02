# The native compilation cache in CI

[PR requirements](../PR_Requirement.md#7-gates) say which jobs run and what
`CI result` means. This page covers the cache both Mac jobs build with.

Each job compiles the 347 C++ files of the vendored llama.cpp in debug, and few
changes touch them. The jobs reuse those objects through `clang-cache`, the
launcher for Clang's own compilation cache that ships with Xcode, so nothing is
downloaded or installed. SwiftPM takes its C compiler from `CC`, and CI points
`CC` at a wrapper, [native-cc.sh](../.github/scripts/native-cc.sh).
[native_cache.py](../.github/scripts/native_cache.py) sets it up and reports on it.

- **What is kept:** Clang's store of C++ objects and the source text they came
  from. Never `.build`, Swift modules or test results. C and Objective-C files
  use Clang modules, which the launcher does not cache, so they always compile.
- **When an object is reused:** only when the compiler, the whole command line
  and the contents of every file it reads are the same. Each run also picks
  three files at random. Where their objects were reused, it compiles them
  again and fails the build if code or data differ. A cold run checks none, and
  a partly warm one may check fewer than three.
- **Which store is restored:** the key names the job, architecture, compiler,
  SDK, checkout path, package manifests and native sources. A pull request
  without an exact match starts from the newest store of the same toolchain.
  When nothing is restored the build is cold: it compiles every file and fills a
  fresh store, which can then be uploaded.
- **What happens to a damaged store:** before the build, the job compiles two
  small files with the restored store: one that every uploaded store holds and a
  new one. If `clang-cache` fails for either, the job warns, discards the store
  and builds cold. The fresh store can be uploaded, unless the damaged one has
  the same key. GitHub never replaces a saved cache, so that key stays cold until
  someone runs `gh cache delete <key>`.
- **Who can write it:** GitHub shows a store saved by a pull request only to
  that pull request. `main` reads only stores that `main` saved.
- **How large it gets:** one build fills about 0.6 GB, or 0.1 GB archived. A
  store over 1 GB is not uploaded, and `main` starts every new one empty.
- **What never uses it:** the release app build and source releases.

Without a working `clang-cache`, `CC` stays empty and the build is the one CI
ran before. When a single cached compilation fails, the wrapper runs plain
`clang` for that file, and the store is not uploaded.

## Check it on a hosted runner

The summary of each Mac job has a *Native compilation cache* table. Its first
line, such as "SwiftPM ran `<runner temp>/native-cache/bin/clang` for 347 of 347
llama.cpp C++ files. The cache handled 347 of them.", counts what the wrapper
itself logged, so it shows which compiler ran. Zero files means that SwiftPM
ignored `CC`, and the job carries a warning. *Check the native compiler cache*
logs the `clang` that the wrapper runs.

The table itself counts every C, C++ and Objective-C file of the build, so its
rows add up to more than 347: other packages have such files too. Files that the
cache failed for have a row of their own and bring a warning. The small files
that test the cache are never counted.

To see the commands, add a step after the tests. SwiftPM's native build system,
the default in Swift 6.3, writes them to `debug.yaml`:

```bash
grep -c "args: \[\"$RUNNER_TEMP/native-cache/bin/clang\"" App/.build/debug.yaml
```

Swift 6.4 builds with SwiftBuild, which writes no `debug.yaml`. Its commands are
in a manifest, on one long line:

```bash
grep -o "\"args\":\[\"$RUNNER_TEMP/native-cache/bin/clang\"" \
  App/.build/out/Intermediates.noindex/XCBuildData/*.xcbuilddata/manifest.json | wc -l
```

The table says whether a store is *eligible for upload*. The log of *Save native
compilations* says whether the upload succeeded.

## Measure it

The first run for new native sources is cold and uploads its store. Run all jobs
again on the same commit for a warm one. Compare the table's compiler seconds and
the `Build complete!` time in each test step. Runners vary, so compare several
runs before claiming a speedup.

## Turn it off

Set the repository variable `CI_NATIVE_CACHE` to `off`. Both jobs then build as
they did before. To remove the cache, delete its five steps and the `CC` lines
from `ci.yml`, the two scripts and their test.
