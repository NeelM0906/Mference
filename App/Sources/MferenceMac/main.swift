import AppKit
import Foundation
import MferenceAppCore

// Must run before SwiftUI creates any Metal device, or long prefills can hit
// the GPU watchdog (spec 4.3.2).
setenv("AGX_RELAX_CDM_CTXSTORE_TIMEOUT", "1", 1)

// Find's file reader runs as a helper copy of this executable, so one bad
// file cannot take the app down (FindExtractionWorker). It shares the app's
// Info.plist, so the first framework that reaches the window server would
// register it as a second Mference in the Dock: claim background-only first.
if CommandLine.arguments.contains(HelperFindExtractor.argument) {
    NSApplication.shared.setActivationPolicy(.prohibited)
    HelperFindExtractor.runHelper()
}

if CommandLine.arguments.contains("--verify-bundle") {
    let failures = BundleSelfCheck.run() + BundleSelfCheck.runFrameworks()
    for failure in failures {
        FileHandle.standardError.write(Data("verify-bundle: \(failure)\n".utf8))
    }
    print(failures.isEmpty ? "verify-bundle: ok" : "verify-bundle: \(failures.count) failure(s)")
    exit(failures.isEmpty ? 0 : 1)
}

#if DEBUG
// The UI harness (debug builds with MFERENCE_UI_HARNESS set): first-run state
// from the fixture, before the shell reads it.
AppRuntime.prepareHarnessDefaults()
#endif

MferenceMacApp.main()
