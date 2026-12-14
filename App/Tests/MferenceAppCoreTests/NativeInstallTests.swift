import Foundation
@testable import MferenceAppCore
import MferenceEngine
import MferenceRepackCore
import Synchronization
import Testing

/// A scripted installer: records each call, reports what the test asks, and
/// can hold an install open until the test releases or cancels it. Nothing
/// here reaches the network or writes a model.
final class ScriptedNativeInstaller: NativeInstalling, @unchecked Sendable {
    struct Call: Equatable { let model: AppModel; let resume: Bool }

    private struct State {
        var saved: [AppModel: SavedNativeInstall] = [:]
        var calls: [Call] = []
        var discarded: [AppModel] = []
        var failure: String?
        /// Saved when a held install is cancelled (what it finished).
        var savedOnCancel: SavedNativeInstall?
    }

    private let state = Mutex(State())
    private let gate = Mutex<CheckedContinuation<Void, Never>?>(nil)
    private let held = Mutex(false)
    /// Reported before the install waits for `release()`; a resumed install
    /// reports `resumeEvents` instead.
    let events: [NativeInstallEvent]
    let resumeEvents: [NativeInstallEvent]
    /// Holds the first `holds` installs open; later ones run straight through.
    private let holdsLeft: Mutex<Int>

    init(events: [NativeInstallEvent] = [.preparing, .copying(completedBytes: 40, totalBytes: 100)],
         resumeEvents: [NativeInstallEvent] = [.preparing], holds: Int = .max) {
        self.events = events
        self.resumeEvents = resumeEvents
        self.holdsLeft = Mutex(holds)
    }

    var calls: [Call] { state.withLock { $0.calls } }
    var discarded: [AppModel] { state.withLock { $0.discarded } }
    var isHeld: Bool { held.withLock { $0 } }
    func setSaved(_ saved: SavedNativeInstall?, for model: AppModel) { state.withLock { $0.saved[model] = saved } }
    func setSavedOnCancel(_ saved: SavedNativeInstall) { state.withLock { $0.savedOnCancel = saved } }
    func setFailure(_ message: String) { state.withLock { $0.failure = message } }

    /// Lets a held install finish.
    func release() {
        gate.withLock { continuation in
            continuation?.resume()
            continuation = nil
        }
    }

    func savedInstall(_ source: NativeInstallSource, in destination: URL) throws -> SavedNativeInstall? {
        state.withLock { $0.saved[source.model] }
    }

    func install(_ source: NativeInstallSource, in destination: URL, resume: Bool,
                 progress: @escaping @Sendable (NativeInstallEvent) -> Void) async throws {
        let failure = state.withLock { state -> String? in
            state.calls.append(Call(model: source.model, resume: resume))
            return state.failure
        }
        if let failure { throw NativeInstallError.failed(failure) }
        for event in resume ? resumeEvents : events { progress(event) }
        let holds = holdsLeft.withLock { left in
            guard left > 0 else { return false }
            left -= 1
            return true
        }
        if holds {
            await withTaskCancellationHandler {
                await withCheckedContinuation { continuation in
                    gate.withLock { $0 = continuation }
                    held.withLock { $0 = true }
                    if Task.isCancelled { release() }
                }
            } onCancel: {
                release()
            }
            held.withLock { $0 = false }
        }
        if Task.isCancelled {
            state.withLock { state in
                if let saved = state.savedOnCancel { state.saved[source.model] = saved }
            }
            throw CancellationError()
        }
        progress(.verifying)
        state.withLock { $0.saved[source.model] = nil }
    }

    func hasResumableSave(_ source: NativeInstallSource, in destination: URL) -> Bool {
        state.withLock { $0.saved[source.model] != nil }
    }

    func discardSaved(_ source: NativeInstallSource, in destination: URL) throws {
        state.withLock { state in
            state.discarded.append(source.model)
            state.saved[source.model] = nil
        }
    }
}

/// Records which models the manager reported installed.
final class InstalledModels: @unchecked Sendable {
    private let models = Mutex<[AppModel]>([])
    var all: [AppModel] { models.withLock { $0 } }
    func append(_ model: AppModel) { models.withLock { $0.append(model) } }
}

@MainActor
final class InstallStates {
    var latest: [AppModel: DownloadState] = [:]
    private var follow: Task<Void, Never>?

    init(_ manager: NativeInstallManager) async {
        let updates = await manager.updates()
        follow = Task { @MainActor [weak self] in
            for await states in updates { self?.latest = states }
        }
    }

    func stop() { follow?.cancel() }
}

@Suite @MainActor struct NativeInstallManagerTests {
    static let qwen = NativeInstallSource.product[.minicpm5]!

    static func manager(_ installer: ScriptedNativeInstaller, destination: URL = temporaryDirectory(),
                        offline: Bool = false, memory: UInt64 = 32 << 30, available: UInt64? = 1 << 40,
                        installed: InstalledModels = InstalledModels()) -> NativeInstallManager {
        NativeInstallManager(destination: destination, sources: NativeInstallSource.product, installer: installer,
                             policy: DownloadManager.Policy(isOffline: { offline },
                                                            memoryFit: MemoryFit(physicalMemory: memory)),
                             availableBytes: { _ in available }, progressInterval: .zero,
                             onInstalled: { installed.append($0) })
    }

    @Test func anApprovedInstallShowsProgressThenInstalls() async throws {
        let destination = temporaryDirectory()
        defer { try? FileManager.default.removeItem(at: destination) }
        let installer = ScriptedNativeInstaller()
        let installed = InstalledModels()
        let manager = Self.manager(installer, destination: destination, installed: installed)
        let states = await InstallStates(manager)
        defer { states.stop() }
        let install = Task { try await manager.install(NativeInstallApproval(confirming: Self.qwen)) }
        await waitUntil("the copy progress") {
            states.latest[.minicpm5] == .downloading(receivedBytes: 40, totalBytes: 100)
        }
        await waitUntil("the held install") { installer.isHeld }
        installer.release()
        let folder = try await install.value
        #expect(folder == destination.appending(path: "minicpm5.gturbo", directoryHint: .isDirectory))
        #expect(installer.calls == [.init(model: .minicpm5, resume: false)])
        #expect(installed.all == [.minicpm5])
        #expect(await manager.state(of: .minicpm5) == .installed(folder))
    }

    @Test func pauseKeepsWhatWasSavedAndTheNextInstallResumes() async throws {
        let installer = ScriptedNativeInstaller()
        installer.setSavedOnCancel(SavedNativeInstall(completedBytes: 40, totalBytes: 100))
        let manager = Self.manager(installer)
        let install = Task { try await manager.install(NativeInstallApproval(confirming: Self.qwen)) }
        await waitUntil("the held install") { installer.isHeld }
        await manager.pause(.minicpm5)
        await #expect(throws: CancellationError.self) { try await install.value }
        #expect(await manager.state(of: .minicpm5) == .paused(receivedBytes: 40, totalBytes: 100))

        let again = Task { try await manager.install(NativeInstallApproval(confirming: Self.qwen)) }
        await waitUntil("the resumed install") { installer.isHeld }
        // It continues from the saved bytes, not from zero: the resumed run
        // has reported no copy progress yet, so only the saved state says 40.
        #expect(await manager.state(of: .minicpm5) == .downloading(receivedBytes: 40, totalBytes: 100))
        installer.release()
        _ = try await again.value
        #expect(installer.calls == [.init(model: .minicpm5, resume: false), .init(model: .minicpm5, resume: true)])
    }

    @Test func offlineModeAndTheMemoryGateRefuseBeforeTheInstallerRuns() async throws {
        let installer = ScriptedNativeInstaller(holds: 0)
        let offline = Self.manager(installer, offline: true)
        await #expect(throws: DownloadError.offline) {
            try await offline.install(NativeInstallApproval(confirming: Self.qwen))
        }
        #expect(await offline.state(of: .minicpm5) == .failed(DownloadError.offline.userMessage))

        let small = Self.manager(installer, memory: 16 << 30)
        let inkling = try #require(NativeInstallSource.product[.inkling2Mini])
        await #expect(throws: DownloadError.self) {
            try await small.install(NativeInstallApproval(confirming: inkling))
        }
        guard case .failed? = await small.state(of: .inkling2Mini) as DownloadState? else {
            Issue.record("Inkling 2 Mini must not install on 16 GB"); return
        }
        #expect(installer.calls.isEmpty)
    }

    @Test func aFreshInstallNeedsItsWholeSizeFreeButAResumeLeavesThatToTheInstaller() async throws {
        let installer = ScriptedNativeInstaller(holds: 0)
        let tight = Self.manager(installer, available: Self.qwen.installedBytes)
        await #expect(throws: DownloadError.self) {
            try await tight.install(NativeInstallApproval(confirming: Self.qwen))
        }
        #expect(installer.calls.isEmpty)
        installer.setSaved(SavedNativeInstall(completedBytes: 10, totalBytes: 100), for: .minicpm5)
        _ = try await tight.install(NativeInstallApproval(confirming: Self.qwen))
        #expect(installer.calls == [.init(model: .minicpm5, resume: true)])
    }

    @Test func whatAnEarlierSessionSavedShowsAsPausedAndDiscardRemovesIt() async throws {
        let installer = ScriptedNativeInstaller(holds: 0)
        installer.setSaved(SavedNativeInstall(completedBytes: 25, totalBytes: 50), for: .maple)
        let manager = Self.manager(installer)
        #expect(await manager.state(of: .maple) == .paused(receivedBytes: 25, totalBytes: 50))
        await manager.discard(.maple)
        #expect(installer.discarded == [.maple])
        #expect(await manager.state(of: .maple) == .notStarted)
    }

    @Test func aSecondApprovalJoinsTheRunningInstall() async throws {
        // Only the first install is held: a second one that failed to join
        // would run through and show up in `calls`, not hang the test.
        let installer = ScriptedNativeInstaller(holds: 1)
        let manager = Self.manager(installer)
        let first = Task { try await manager.install(NativeInstallApproval(confirming: Self.qwen)) }
        await waitUntil("the held install") { installer.isHeld }
        let second = Task { try await manager.install(NativeInstallApproval(confirming: Self.qwen)) }
        let deadline = ContinuousClock.now + .seconds(10)
        while await manager.joinedInstalls < 1, ContinuousClock.now < deadline {
            try await Task.sleep(for: .milliseconds(2))
        }
        #expect(await manager.joinedInstalls == 1)
        installer.release()
        let one = try await first.value
        let two = try await second.value
        #expect(one == two)
        #expect(installer.calls.count == 1)
    }

    @Test func anInstallerFailureLandsInTheRowAndOnlyPinnedApprovalsStart() async throws {
        let installer = ScriptedNativeInstaller(holds: 0)
        installer.setFailure("The download server answered 503. Try again later.")
        let manager = Self.manager(installer)
        await #expect(throws: NativeInstallError.self) {
            try await manager.install(NativeInstallApproval(confirming: Self.qwen))
        }
        #expect(await manager.state(of: .minicpm5) == .failed("The download server answered 503. Try again later."))

        let forged = NativeInstallSource(model: .minicpm5, installerName: "qwen36original",
                                         downloadBytes: 1, installedBytes: 1)
        await #expect(throws: DownloadError.approvalMismatch) {
            try await manager.install(NativeInstallApproval(confirming: forged))
        }
        let quick = NativeInstallSource(model: .quick, installerName: "quick", downloadBytes: 1, installedBytes: 1)
        await #expect(throws: DownloadError.noSource(.quick)) {
            try await manager.install(NativeInstallApproval(confirming: quick))
        }
        #expect(installer.calls == [.init(model: .minicpm5, resume: false)])
    }
}

@Suite struct RepackNativeInstallerTests {
    @Test func theAppInstallsTheFourNativeModelsWithTheInstallersOwnPins() throws {
        let product = NativeInstallSource.product
        #expect(Set(product.keys) == [.minicpm5, .minicpm5_1b, .maple, .inkling2Mini])
        let names: [AppModel: String] = [.minicpm5: "minicpm5", .minicpm5_1b: "minicpm5-1b",
                                         .maple: "maple", .inkling2Mini: "inkling2mini"]
        for (model, source) in product {
            let supported = try #require(SupportedModelSource.named(source.installerName))
            #expect(source.model == model)
            #expect(source.installerName == names[model])
            #expect(source.directoryName == "\(names[model]!).gturbo")
            #expect(source.installedBytes == supported.installedBytes)
            #expect(source.downloadBytes == supported.approximateDownloadBytes)
            #expect(source.installedBytes > 0)
        }
        // None of them is a GGUF download the app already fetches itself.
        #expect(Set(product.keys).isDisjoint(with: Set(DownloadSource.product.keys)))
    }

    @Test func optionsAreTheCommandsWithResumeAndNoToken() throws {
        let destination = URL(fileURLWithPath: "/tmp/mference-native-options", isDirectory: true)
        let installer = RepackNativeInstaller()
        for source in NativeInstallSource.product.values {
            let supported = try #require(SupportedModelSource.named(source.installerName))
            let fresh = try installer.options(source, in: destination, resume: false)
            let resumed = try installer.options(source, in: destination, resume: true)
            #expect(fresh.outputDir == destination.appending(path: source.directoryName).path)
            #expect(fresh.repoID == supported.repoID)
            #expect(fresh.revision == supported.revision)
            #expect(fresh.requireKnownSource)
            #expect(fresh.minFreeReserveBytes == supported.reserveBytes)
            #expect(!fresh.overwrite && !fresh.resume && resumed.resume)
            #expect(fresh.token == nil)
            #expect(fresh.sidecarPolicy == .default)
            #expect((fresh.ggufPin != nil) == (source.model == .inkling2Mini))
        }
    }

    @Test func theInstallSessionRefusesHostsOutsideHuggingFace() async throws {
        #expect(NativeInstallHostGuard.isAllowed(URL(string: "https://huggingface.co/x")))
        #expect(NativeInstallHostGuard.isAllowed(URL(string: "https://cas-bridge.xethub.hf.co/x")))
        #expect(!NativeInstallHostGuard.isAllowed(URL(string: "http://huggingface.co/x")))
        #expect(!NativeInstallHostGuard.isAllowed(URL(string: "https://huggingface.co.evil.example/x")))
        #expect(!NativeInstallHostGuard.isAllowed(URL(string: "https://127.0.0.1/x")))
        #expect(NativeInstallHostGuard.protocolClasses.first == NativeInstallHostGuard.self)
        // The very session an install runs with: a refused host fails in the
        // guard, before any connection is made.
        let options = try RepackNativeInstaller().options(NativeInstallSource.product[.minicpm5_1b]!,
                                                          in: temporaryDirectory(), resume: false)
        var refused: Error?
        do {
            _ = try await options.downloadSession.response(for: URLRequest(url: URL(string: "https://evil.example/m")!))
        } catch {
            refused = error
        }
        let error = try #require(refused)
        #expect(NativeInstallHostGuard.refusedHost(error) == "evil.example")
        #expect(RepackNativeInstaller.message(error) == DownloadError.hostNotAllowed("evil.example").userMessage)
    }

    /// A Hugging Face request that redirects to another host must fail in the
    /// guard too: URLSession asks the protocols again for the redirected
    /// request. `RedirectingProtocol` stands in for Hugging Face.
    @Test func aRedirectOffHuggingFaceIsRefusedToo() async throws {
        let configuration = URLSessionConfiguration.ephemeral
        configuration.protocolClasses = [RedirectingProtocol.self] + NativeInstallHostGuard.protocolClasses
        let session = URLSession(configuration: configuration)
        defer { session.invalidateAndCancel() }
        var refused: Error?
        do {
            _ = try await session.data(for: URLRequest(url: URL(string: "https://huggingface.co/redirect-me")!))
        } catch {
            refused = error
        }
        let error = try #require(refused)
        #expect(NativeInstallHostGuard.refusedHost(error) == "evil.example")
        #expect(RedirectingProtocol.redirected.withLock { $0 } >= 1)
    }

    /// Opening Settings > Models on a Mac with no `~/llm-models` must not
    /// create it, nor leave lock files beside the installs.
    @Test func readingStateWithNothingSavedLeavesTheDiskAlone() throws {
        let parent = temporaryDirectory()
        defer { try? FileManager.default.removeItem(at: parent) }
        let installer = RepackNativeInstaller()
        let missing = parent.appending(path: "llm-models", directoryHint: .isDirectory)
        for source in NativeInstallSource.product.values {
            #expect(try installer.savedInstall(source, in: missing) == nil)
            try installer.discardSaved(source, in: missing)
            #expect(try installer.savedInstall(source, in: parent) == nil)
        }
        #expect(!FileManager.default.fileExists(atPath: missing.path))
        #expect(try FileManager.default.contentsOfDirectory(atPath: parent.path).isEmpty)
    }

    /// A checkpoint without its partial folder is the installer's "corrupt"
    /// state: the row says it can't continue, instead of offering a resume,
    /// and Cancel removes it so the next install starts over.
    @Test func aHalfSavedInstallIsReportedNotResumedAndCanBeDiscarded() throws {
        let destination = temporaryDirectory()
        defer { try? FileManager.default.removeItem(at: destination) }
        let source = try #require(NativeInstallSource.product[.minicpm5_1b])
        let installer = RepackNativeInstaller()
        let checkpoint = destination.appending(path: source.directoryName + ".resume.json")
        try Data("{}".utf8).write(to: checkpoint)
        #expect(throws: NativeInstallError.self) { try installer.savedInstall(source, in: destination) }
        try installer.discardSaved(source, in: destination)
        #expect(!FileManager.default.fileExists(atPath: checkpoint.path))
        #expect(try installer.savedInstall(source, in: destination) == nil)
        // A partial folder without its checkpoint goes the same way.
        let partial = destination.appending(path: source.directoryName + ".partial", directoryHint: .isDirectory)
        try FileManager.default.createDirectory(at: partial, withIntermediateDirectories: true)
        #expect(throws: NativeInstallError.self) { try installer.savedInstall(source, in: destination) }
        try installer.discardSaved(source, in: destination)
        #expect(!FileManager.default.fileExists(atPath: partial.path))
    }

    @Test func retryAfterInterruptionPreservesFilesAndHonorsTheInstallerLock() async throws {
        let destination = temporaryDirectory()
        defer { try? FileManager.default.removeItem(at: destination) }
        let source = try #require(NativeInstallSource.product[.minicpm5_1b])
        let output = destination.appending(path: source.directoryName).path
        let partial = URL(fileURLWithPath: output + ".partial")
        let files = FileManager.default
        try files.createDirectory(at: partial, withIntermediateDirectories: true)
        let sentinel = partial.appending(path: "keep")
        try Data([1, 2, 3]).write(to: sentinel)

        let installer = RepackNativeInstaller(hasNetwork: { false })
        #expect(throws: NativeInstallError.interrupted) {
            try installer.savedInstall(source, in: destination)
        }
        // The approved retry reaches fresh-install policy. An offline Mac
        // never moves the staging folder or contacts the network.
        let manager = NativeInstallManager(destination: destination, sources: [source.model: source],
                                           installer: installer, availableBytes: { _ in UInt64.max })
        await #expect(throws: NativeInstallError.failed(RepackNativeInstaller.offlineMessage)) {
            try await manager.install(NativeInstallApproval(confirming: source))
        }
        do {
            let lock = try InstallLock.acquire(outputDirectory: output)
            defer { withExtendedLifetime(lock) {} }
            #expect(throws: RepackError.self) { try RepackNativeInstaller.preserveInterruptedSave(at: output) }
            #expect(try Data(contentsOf: sentinel) == Data([1, 2, 3]))
        }
        try RepackNativeInstaller.preserveInterruptedSave(at: output)
        #expect(try installer.savedInstall(source, in: destination) == nil)
        let backups = try files.contentsOfDirectory(at: destination, includingPropertiesForKeys: nil)
            .filter { $0.lastPathComponent.hasPrefix("Interrupted install ") }
        let backup = try #require(backups.first)
        #expect(try Data(contentsOf: backup.appending(path: partial.lastPathComponent).appending(path: "keep"))
            == Data([1, 2, 3]))
    }

    @Test func recoveryNeverMovesAPairedSaveOrAnExistingInstall() throws {
        let destination = temporaryDirectory()
        defer { try? FileManager.default.removeItem(at: destination) }
        let source = try #require(NativeInstallSource.product[.minicpm5_1b])
        let output = destination.appending(path: source.directoryName).path
        let files = FileManager.default
        let checkpoint = URL(fileURLWithPath: output + ".resume.json")
        try Data("invalid".utf8).write(to: checkpoint)
        try files.createDirectory(atPath: output + ".partial", withIntermediateDirectories: true)
        try RepackNativeInstaller.preserveInterruptedSave(at: output)
        #expect(files.fileExists(atPath: output + ".partial"))
        #expect(try Data(contentsOf: checkpoint) == Data("invalid".utf8))
        try files.moveItem(atPath: output + ".partial", toPath: output)
        try RepackNativeInstaller.preserveInterruptedSave(at: output)
        #expect(files.fileExists(atPath: output))
        #expect(try Data(contentsOf: checkpoint) == Data("invalid".utf8))
    }

    /// With no network an install that is about to start fails at once with
    /// a plain message, as a GGUF download does, instead of waiting at 0 B;
    /// nothing is written. Once running, the installer's session keeps
    /// waiting through a short drop (a Wi-Fi roam, waking from sleep).
    @Test func beforeAnInstallStartsWithNoNetworkItFailsAtOnce() async throws {
        let destination = temporaryDirectory()
        defer { try? FileManager.default.removeItem(at: destination) }
        let installer = RepackNativeInstaller(hasNetwork: { false })
        let started = ContinuousClock.now
        await #expect(throws: NativeInstallError.failed(RepackNativeInstaller.offlineMessage)) {
            try await installer.install(NativeInstallSource.product[.minicpm5_1b]!, in: destination,
                                        resume: false, progress: { _ in })
        }
        #expect(ContinuousClock.now - started < .seconds(5))
        #expect(try FileManager.default.contentsOfDirectory(atPath: destination.path).isEmpty)
        // The session itself still waits for connectivity, as the command's does.
        let options = try installer.options(NativeInstallSource.product[.minicpm5_1b]!, in: destination, resume: false)
        #expect(options.downloadSession.policy == RemoteDownloadSessionPolicy())
    }

    /// Hugging Face unreachable on a connected Mac (DNS, a proxy, an outage)
    /// is not reported as "offline".
    @Test func anUnreachableHostSaysSoWithoutClaimingTheMacIsOffline() {
        for code in [URLError.Code.notConnectedToInternet, .networkConnectionLost, .cannotFindHost,
                     .cannotConnectToHost, .dnsLookupFailed, .dataNotAllowed, .internationalRoamingOff] {
            let message = RepackNativeInstaller.message(URLError(code))
            #expect(message == RepackNativeInstaller.unreachableMessage, "\(code)")
            #expect(!message.contains("not connected"), "\(code)")
        }
        #expect(!RepackNativeInstaller.offlineMessage.contains("kept"))
    }

    @Test func installerProgressMapsToThreePhases() {
        #expect(RepackNativeInstaller.event(.downloadingMetadata) == .preparing)
        #expect(RepackNativeInstaller.event(.planning(downloadBytes: 1, outputBytes: 1)) == .preparing)
        #expect(RepackNativeInstaller.event(.reservingOutput(bytes: 1)) == .preparing)
        #expect(RepackNativeInstaller.event(.copyingPayload(reusedBytes: 30, downloadedThisRunBytes: 20, totalBytes: 100))
            == .copying(completedBytes: 50, totalBytes: 100))
        #expect(RepackNativeInstaller.event(.copyingPayload(reusedBytes: 90, downloadedThisRunBytes: 20, totalBytes: 100))
            == .copying(completedBytes: 100, totalBytes: 100))
        #expect(RepackNativeInstaller.event(.hashingOutput("x")) == .verifying)
        #expect(RepackNativeInstaller.event(.finalizing) == .verifying)
    }
}

@Suite @MainActor struct NativeInstallLibraryTests {
    static func library(memory: UInt64, installer: ScriptedNativeInstaller = ScriptedNativeInstaller(holds: 0))
        -> ModelLibrary {
        let fit = MemoryFit(physicalMemory: memory)
        let installs = NativeInstallManager(destination: temporaryDirectory(), sources: NativeInstallSource.product,
                                            installer: installer, policy: DownloadManager.Policy(memoryFit: fit))
        return ModelLibrary(engine: AppServices.fakeEngine(installed: [.quick], physicalMemory: memory),
                            downloads: DownloadManager(destination: temporaryDirectory(), allowedHosts: []),
                            installs: installs, settings: AppSettings(store: InMemorySettingsStore()),
                            memoryFit: fit, chipName: nil)
    }

    @Test func nativeModelsAreInstallableRowsWithBothSizes() async throws {
        let library = Self.library(memory: 32 << 30)
        await library.refresh()
        for model in [AppModel.minicpm5, .minicpm5_1b, .maple, .inkling2Mini] {
            let source = try #require(NativeInstallSource.product[model])
            let row = try #require(library.row(for: model))
            #expect(row.state == .downloadable, "\(model)")
            #expect(row.sizeBytes == source.installedBytes, "\(model)")
            #expect(row.downloadBytes == (source.downloadBytes == source.installedBytes ? nil : source.downloadBytes))
            #expect(library.installSource(for: model) == source)
            #expect(library.downloadSource(for: model) == nil)
        }
        // The GGUF models still download, not install.
        #expect(library.installSource(for: .deep) == nil)
        #expect(library.downloadSource(for: .deep) == DownloadSource.deep)
    }

    @Test func inklingIsNotOfferedBelowThirtyTwoGigabytes() async throws {
        let library = Self.library(memory: 16 << 30)
        await library.refresh()
        guard case .notOffered? = library.row(for: .inkling2Mini)?.state else {
            Issue.record("Inkling 2 Mini needs 32 GB"); return
        }
        #expect(library.installSource(for: .inkling2Mini) == nil)
        #expect(library.installSource(for: .minicpm5_1b) != nil)
    }

    /// An install the engine found but skipped (an older build, a gated
    /// runner) keeps the engine's reason: the row must not offer to download
    /// a second copy of a model the person already has.
    @Test func anInstallTheEngineSkippedKeepsItsReasonInsteadOfOfferingASecondCopy() async throws {
        let fit = MemoryFit(physicalMemory: 32 << 30)
        let skipped = EngineCatalogSkip(location: URL(fileURLWithPath: "/lib/minicpm5.gturbo"),
                                        reason: "not runnable (minicpm5): manifest arch mismatch",
                                        modelID: AppModel.minicpm5.modelID)
        let catalog = EngineCatalog(models: AppServices.fakeCatalog([.quick]).models, skipped: [skipped])
        let engine = EngineService(discover: { catalog }, makeHost: { catalog, observer in
            EngineHost(catalog: catalog, backends: [FakeEngineBackend(engine: .llamaCpp)], observer: observer)
        }, physicalMemory: 32 << 30)
        let installs = NativeInstallManager(destination: temporaryDirectory(), sources: NativeInstallSource.product,
                                            installer: ScriptedNativeInstaller(holds: 0),
                                            policy: DownloadManager.Policy(memoryFit: fit))
        let library = ModelLibrary(engine: engine, downloads: nil, installs: installs,
                                   settings: AppSettings(store: InMemorySettingsStore()), memoryFit: fit, chipName: nil)
        await library.refresh()
        #expect(library.row(for: .minicpm5)?.state == .notInstalled(reason: "not runnable (minicpm5): manifest arch mismatch"))
        #expect(library.installSource(for: .minicpm5) == nil)
        // A model that is simply missing still installs.
        #expect(library.row(for: .maple)?.state == .downloadable)
        #expect(library.installSource(for: .maple) != nil)
    }

    /// Below a native model's floor the picker gives the memory reason; the
    /// library still knows the install (its size), and does not offer it.
    @Test @MainActor func aNativeModelBelowItsFloorKeepsItsInstallSize() async throws {
        let fit = MemoryFit(physicalMemory: 24 << 30)
        let installs = NativeInstallManager(destination: temporaryDirectory(), sources: NativeInstallSource.product,
                                            installer: ScriptedNativeInstaller(holds: 0),
                                            policy: DownloadManager.Policy(memoryFit: fit))
        let library = ModelLibrary(engine: AppServices.fakeEngine(installed: [.quick], physicalMemory: 24 << 30),
                                   downloads: nil, installs: installs,
                                   settings: AppSettings(store: InMemorySettingsStore()), memoryFit: fit, chipName: nil)
        await library.refresh()
        let source = try #require(NativeInstallSource.product[.inkling2Mini])
        let row = try #require(library.row(for: .inkling2Mini))
        guard case .notOffered = row.state else { Issue.record("expected not offered: \(row.state)"); return }
        #expect(row.sizeBytes == source.installedBytes)
        #expect(row.isNativeInstall)
        #expect(library.installSource(for: .inkling2Mini) == nil)
    }

    /// Rows know which models install natively, and whether a failed
    /// install left something to resume (Retry's disk check depends on it).
    @Test func rowsCarryTheNativeInstallAndResumableFlags() async throws {
        let installer = ScriptedNativeInstaller(holds: 0)
        installer.setFailure("The download stopped.")
        let fit = MemoryFit(physicalMemory: 32 << 30)
        let installs = NativeInstallManager(destination: temporaryDirectory(), sources: NativeInstallSource.product,
                                            installer: installer, policy: DownloadManager.Policy(memoryFit: fit))
        let library = ModelLibrary(engine: AppServices.fakeEngine(installed: [.quick], physicalMemory: 32 << 30),
                                   downloads: DownloadManager(destination: temporaryDirectory(), allowedHosts: []),
                                   installs: installs, settings: AppSettings(store: InMemorySettingsStore()),
                                   memoryFit: fit, chipName: nil)
        // Both installs fail; only MiniCPM5 left something to resume.
        installer.setSaved(SavedNativeInstall(completedBytes: 30, totalBytes: 60), for: .minicpm5)
        for model in [AppModel.minicpm5, .maple] {
            _ = try? await installs.install(NativeInstallApproval(confirming: NativeInstallSource.product[model]!))
        }
        await library.refresh()
        guard case .failed? = library.row(for: .minicpm5)?.state, case .failed? = library.row(for: .maple)?.state else {
            Issue.record("both installs should show failed"); return
        }
        #expect(library.row(for: .maple)?.isNativeInstall == true)
        #expect(library.row(for: .deep)?.isNativeInstall == false)
        #expect(library.row(for: .minicpm5)?.hasSavedInstall == true)
        #expect(library.row(for: .maple)?.hasSavedInstall == false)
    }

    /// Whether something is saved is read without the installer's lock, so a
    /// row never races a running install (or the manager) for it.
    @Test func savedStateForRetryIsReadWithoutTheInstallLock() throws {
        let destination = temporaryDirectory()
        defer { try? FileManager.default.removeItem(at: destination) }
        let source = try #require(NativeInstallSource.product[.minicpm5_1b])
        let output = destination.appending(path: source.directoryName).path
        try FileManager.default.createDirectory(atPath: output + ".partial", withIntermediateDirectories: true)
        try Data("{}".utf8).write(to: URL(fileURLWithPath: output + ".resume.json"))
        let held = try InstallLock.acquire(outputDirectory: output)
        defer { withExtendedLifetime(held) {} }
        let manager = NativeInstallManager(destination: destination, sources: NativeInstallSource.product,
                                           installer: RepackNativeInstaller(hasNetwork: { true }))
        #expect(manager.hasSavedInstall(.minicpm5_1b))
        #expect(!manager.hasSavedInstall(.maple))
    }

    /// Half a save (the folder or the checkpoint alone) cannot be resumed,
    /// so it does not count for Retry; Cancel still removes it.
    @Test func halfASaveDoesNotCountAsResumable() throws {
        let destination = temporaryDirectory()
        defer { try? FileManager.default.removeItem(at: destination) }
        let source = try #require(NativeInstallSource.product[.minicpm5_1b])
        let output = destination.appending(path: source.directoryName).path
        let installer = RepackNativeInstaller(hasNetwork: { true })
        try FileManager.default.createDirectory(atPath: output + ".partial", withIntermediateDirectories: true)
        #expect(!installer.hasResumableSave(source, in: destination))
        try FileManager.default.removeItem(atPath: output + ".partial")
        try Data("{}".utf8).write(to: URL(fileURLWithPath: output + ".resume.json"))
        #expect(!installer.hasResumableSave(source, in: destination))
        try FileManager.default.createDirectory(atPath: output + ".partial", withIntermediateDirectories: true)
        #expect(installer.hasResumableSave(source, in: destination))
    }

    @Test func aSavedInstallShowsPausedInItsRow() async throws {
        let installer = ScriptedNativeInstaller(holds: 0)
        installer.setSaved(SavedNativeInstall(completedBytes: 30, totalBytes: 60), for: .maple)
        let library = Self.library(memory: 32 << 30, installer: installer)
        await library.refresh()
        #expect(library.row(for: .maple)?.state == .paused(fraction: 0.5, receivedBytes: 30, totalBytes: 60))
    }
}

/// Answers one Hugging Face URL with a redirect to a host outside it.
final class RedirectingProtocol: URLProtocol, @unchecked Sendable {
    static let redirected = Mutex(0)

    override class func canInit(with request: URLRequest) -> Bool {
        request.url?.absoluteString == "https://huggingface.co/redirect-me"
    }

    override class func canonicalRequest(for request: URLRequest) -> URLRequest { request }

    override func startLoading() {
        let target = URL(string: "https://evil.example/stolen")!
        let response = HTTPURLResponse(url: request.url!, statusCode: 302, httpVersion: "HTTP/1.1",
                                       headerFields: ["Location": target.absoluteString])!
        Self.redirected.withLock { $0 += 1 }
        client?.urlProtocol(self, wasRedirectedTo: URLRequest(url: target), redirectResponse: response)
    }

    override func stopLoading() {}
}
