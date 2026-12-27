import Foundation
import Testing
import MferenceEngine

/// Opt-in check of discovery over this machine's real library roots. Gate:
/// `MFERENCE_ENGINE_CATALOG_CHECK=1`. Reads GGUF headers only; loads no
/// model. Expects every supported model installed on a Mac with 32 GB or more.
@Suite struct EngineCatalogInstalledTests {
    private static let enabled = ProcessInfo.processInfo.environment["MFERENCE_ENGINE_CATALOG_CHECK"] == "1"

    @Test(.enabled(if: enabled)) func realLibraryListsExactlyTheSupportedModels() {
        let started = ContinuousClock.now
        let catalog = EngineCatalogDiscovery.discoverDefault()
        let elapsed = started.duration(to: .now)
        for model in catalog.models {
            FileHandle.standardError.write(Data(
                "[engine catalog] \(model.id) engine=\(model.engine.rawValue) context=\(model.contextLength) bytes=\(model.sizeBytes) at \(model.location.path)\n".utf8))
        }
        for skip in catalog.skipped {
            FileHandle.standardError.write(Data(
                "[engine catalog] skipped \(skip.location.path): \(skip.reason)\n".utf8))
        }
        FileHandle.standardError.write(Data("[engine catalog] discovery took \(elapsed)\n".utf8))
        #expect(catalog.models.map(\.id).sorted() == EngineProductSlot.allCases.map(\.modelID).sorted())
    }
}
