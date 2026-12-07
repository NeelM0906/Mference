import Foundation
@testable import MferenceAppCore
import MferenceEngine
import Testing

/// Issue #9: an install the app finds but cannot use (its receipt names
/// another folder, because the folder was moved) says why, instead of "Not
/// installed", and Settings › Models offers Reinstall.
@Suite struct UnusableInstallTests {
    static let movedReason = "incomplete install: trusted install receipt invalid: model directory mismatch"

    /// A `.gturbo` folder whose receipt says it was installed at `original`.
    static func movedInstall(named name: String = "maple.gturbo", original: String) throws -> URL {
        let folder = FileManager.default.temporaryDirectory
            .appending(path: "unusable-\(UUID().uuidString)", directoryHint: .isDirectory)
            .appending(path: name, directoryHint: .isDirectory)
        try FileManager.default.createDirectory(at: folder, withIntermediateDirectories: true)
        let receipt = """
        {"schemaVersion":1,"manifestSha256":"ab","modelDirectoryPath":"\(original)",
         "verificationTimestamp":"2026-11-20T10:00:00Z","toolVersion":"1","files":{}}
        """
        try Data(receipt.utf8).write(to: folder.appending(path: UnusableInstall.receiptName))
        return folder
    }

    @Test func aMovedInstallSaysWhereItWasInstalled() throws {
        let folder = try Self.movedInstall(original: "/Users/someone/llm-models/maple.gturbo")
        let reason = try #require(UnusableInstall.reason(for: .maple, location: folder, engineReason: Self.movedReason,
                                                         scannedRoots: [URL(fileURLWithPath: "/Users/someone/llm-models")]))
        #expect(UnusableInstall.isUnusable(reason))
        #expect(reason.contains("/Users/someone/llm-models/maple.gturbo"))
        #expect(reason.contains("moved"))
        #expect(!reason.contains("Not installed"))
        #expect(reason.contains("Move it back"))
    }

    /// Review R5-2: "Move it back" only where Mference looks for models;
    /// an install made elsewhere (a CLI checkout, another disk) would vanish.
    @Test func moveBackIsAdvisedOnlyIntoAFolderMferenceReads() throws {
        let folder = try Self.movedInstall(original: "/Volumes/Other/models/maple.gturbo")
        let elsewhere = try #require(UnusableInstall.reason(for: .maple, location: folder, engineReason: Self.movedReason,
                                                           scannedRoots: [URL(fileURLWithPath: "/Users/someone/llm-models")]))
        #expect(!elsewhere.contains("Move it back"), "\(elsewhere)")
        #expect(elsewhere.contains("/Volumes/Other/models/maple.gturbo"))
        let scanned = try #require(UnusableInstall.reason(for: .maple, location: folder, engineReason: Self.movedReason,
                                                         scannedRoots: [URL(fileURLWithPath: "/Volumes/Other/models/")]))
        #expect(scanned.contains("Move it back"))
    }

    /// Review R1-3: the reason names no action the row may not offer;
    /// Settings › Models adds Reinstall only where it can start one.
    @Test(arguments: [movedReason, "incomplete install: packed_experts/layout.json is missing"])
    func theReasonPromisesNoReinstall(engineReason: String) throws {
        let folder = try Self.movedInstall(original: "/Users/someone/llm-models/maple.gturbo")
        let reason = try #require(UnusableInstall.reason(for: .maple, location: folder, engineReason: engineReason))
        #expect(!reason.lowercased().contains("reinstall"), "\(reason)")
    }

    @Test func aRenamedFolderIsMatchedByWhereItWasInstalled() throws {
        let folder = try Self.movedInstall(named: "old models", original: "/Users/someone/llm-models/minicpm5-1b.gturbo")
        #expect(UnusableInstall.reason(for: .minicpm5_1b, location: folder, engineReason: Self.movedReason) != nil)
        #expect(UnusableInstall.reason(for: .maple, location: folder, engineReason: Self.movedReason) == nil,
                "another model's folder is not this model's")
    }

    @Test(arguments: [
        ("incomplete install: packed_experts/layout.json is missing", true),
        ("incomplete install: in-progress install staging directory", false),
        ("incomplete install: maple.gturbo.install.lock is held by a running install", false),
    ])
    func otherSkipsAreMappedOnlyWhenThePersonCanActOnThem(engineReason: String, unusable: Bool) throws {
        let folder = try Self.movedInstall(original: "/x/maple.gturbo")
        let reason = UnusableInstall.reason(for: .maple, location: folder, engineReason: engineReason)
        #expect((reason != nil) == unusable)
        if let reason {
            #expect(reason.contains("incomplete"))
            // Review R2-8: says what to do even where Reinstall can't start.
            #expect(reason.contains("Remove that folder"))
            // Review R3-9: the same skip covers an install from an older version.
            #expect(reason.contains("older version"))
        }
    }

    @Test func gguFModelsAreNeverMappedHere() throws {
        let folder = try Self.movedInstall(named: "qwen4.gturbo", original: "/x/qwen4.gturbo")
        #expect(UnusableInstall.reason(for: .qwen4, location: folder, engineReason: Self.movedReason) == nil)
    }

    /// The picker row: the reason instead of the generic "Not installed".
    @Test func thePickerListsTheReason() throws {
        let folder = try Self.movedInstall(original: "/Users/someone/llm-models/maple.gturbo")
        let catalog = EngineCatalog(models: [], skipped: [EngineCatalogSkip(location: folder, reason: Self.movedReason)])
        let rows = EngineService.options(catalog: catalog, status: EngineHostStatus(), physicalMemory: 32 << 30)
        let maple = try #require(rows.first { $0.model == .maple })
        guard case .notInstalled(let reason) = maple.availability else { Issue.record("\(maple)"); return }
        #expect(UnusableInstall.isUnusable(reason))
        #expect(maple.location?.standardizedFileURL == folder.standardizedFileURL)
        let minicpm = try #require(rows.first { $0.model == .minicpm5 })
        #expect(minicpm.availability == .notInstalled(reason: EngineService.notInstalledReason(.minicpm5)))
    }

    /// Settings › Models: the row keeps the reason and offers Reinstall,
    /// except when reinstalling would write into the very folder it is in.
    @Test @MainActor func settingsOffersReinstall() async throws {
        let folder = try Self.movedInstall(original: "/Users/someone/llm-models/maple.gturbo")
        for (destination, offered) in [(FileManager.default.temporaryDirectory.appending(path: UUID().uuidString), true),
                                       (folder.deletingLastPathComponent(), false)] {
            let fit = MemoryFit(physicalMemory: 32 << 30)
            let catalog = EngineCatalog(models: AppServices.fakeCatalog([.quick]).models,
                                        skipped: [EngineCatalogSkip(location: folder, reason: Self.movedReason)])
            let engine = EngineService(discover: { catalog }, makeHost: { catalog, observer in
                EngineHost(catalog: catalog, backends: [FakeEngineBackend(engine: .llamaCpp)], observer: observer)
            }, physicalMemory: 32 << 30)
            let installs = NativeInstallManager(destination: destination, sources: NativeInstallSource.product,
                                                installer: ScriptedNativeInstaller(holds: 0),
                                                policy: DownloadManager.Policy(memoryFit: fit))
            let library = ModelLibrary(engine: engine, downloads: nil, installs: installs,
                                       settings: AppSettings(store: InMemorySettingsStore()), memoryFit: fit,
                                       chipName: nil)
            await library.refresh()
            guard case .notInstalled(let reason)? = library.row(for: .maple)?.state else {
                Issue.record("\(String(describing: library.row(for: .maple)))"); continue
            }
            #expect(UnusableInstall.isUnusable(reason))
            #expect((library.installSource(for: .maple) != nil) == offered)
            #expect(library.row(for: .maple)?.isNativeInstall == offered)
        }
    }
}
