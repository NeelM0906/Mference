import Foundation
import MferenceAppCore
@testable import MferenceAppUI
import Testing

@Suite struct MenuBarTests {
    static let memory32: UInt64 = 32 << 30
    static let memory16: UInt64 = 16 << 30

    static let options: [ModelOption] = [
        ModelOption(model: .gemma4_12b, availability: .loaded, sizeBytes: DownloadSource.gemma4_12b.totalBytes),
        ModelOption(model: .minicpm5_15b, availability: .notInstalled(reason: "Not installed.")),
        ModelOption(model: .swiftQwen4, availability: .ready, sizeBytes: DownloadSource.swiftQwen4.totalBytes),
    ]

    /// "8.7 GB": what the pinned files of `source` keep in memory.
    static func memory(_ source: DownloadSource) -> String {
        MenuBarSummary.gigabytes(MemoryFit(physicalMemory: memory32)
            .estimatedResidentBytes(source.model, sizeBytes: source.totalBytes))
    }

    static func summary(_ status: EngineServiceStatus, memory: UInt64 = memory32, idle: Int = 10,
                        entries: [ModelEntry] = []) -> MenuBarSummary {
        MenuBarSummary(status: status, options: options, entries: entries, idleUnloadMinutes: idle,
                       physicalMemory: memory)
    }

    @Test func loadedShowsModelMemoryAndIdleUnload() {
        let summary = Self.summary(EngineServiceStatus(phase: .ready, residentModel: .gemma4_12b))
        #expect(summary.headline == "Gemma 4 12B · Loaded")
        #expect(summary.details == ["Idle", "About \(Self.memory(.gemma4_12b)) in memory · unloads after 10 min idle"])
        #expect(summary.unloadDisabledReason == nil)
        #expect(summary.switchDisabledReason == nil)
        #expect(summary.symbol == "cpu.fill")
        let never = Self.summary(EngineServiceStatus(phase: .ready, residentModel: .gemma4_12b), idle: 0)
        #expect(never.details.last == "About \(Self.memory(.gemma4_12b)) in memory · stays loaded")
    }

    @Test func answeringCountsWaitingRequests() {
        let summary = Self.summary(EngineServiceStatus(phase: .ready, residentModel: .gemma4_12b,
                                                       isGenerating: true, queuedRequests: 2))
        #expect(summary.details.first == "Answering · 2 requests waiting")
        #expect(summary.symbol == "ellipsis.bubble.fill")
    }

    /// Loads cannot be interrupted, so Unload and switching wait, with the reason.
    @Test func loadingDisablesUnloadAndSwitchWithTheReason() {
        let summary = Self.summary(EngineServiceStatus(phase: .loading, targetModel: .swiftQwen4, queuedRequests: 1))
        #expect(summary.headline == "Loading Swift-Qwen4 35B")
        #expect(summary.details == ["About \(Self.memory(.swiftQwen4)) in memory when loaded", "1 request waiting, then answers"])
        #expect(summary.unloadDisabledReason == "Unload after this load")
        #expect(summary.switchDisabledReason == "Switch after this load")
        #expect(summary.modelRows.allSatisfy { !$0.isEnabled })
    }

    @Test func emptyAndUnloading() {
        let empty = Self.summary(.empty)
        #expect(empty.headline == "No model in memory")
        #expect(empty.unloadDisabledReason == "No model in memory")
        #expect(empty.switchDisabledReason == nil)
        let unloading = Self.summary(EngineServiceStatus(phase: .unloading, targetModel: .gemma4_12b))
        #expect(unloading.headline == "Unloading Gemma 4 12B")
        #expect(unloading.unloadDisabledReason == "Unloading now")
    }

    @Test func failedLoadOffersRetry() {
        let summary = Self.summary(EngineServiceStatus(phase: .empty, lastLoadFailure: "Out of memory.",
                                                       lastLoadFailureModel: .swiftQwen4))
        #expect(summary.details.last == "Swift-Qwen4 35B didn't load: Out of memory.")
        #expect(summary.retryModel == .swiftQwen4)
        #expect(summary.symbol == "exclamationmark.triangle")
    }

    @Test func modelRowsShowFitAndInstallState() {
        let rows = Self.summary(EngineServiceStatus(phase: .ready, residentModel: .gemma4_12b)).modelRows
        func row(_ model: AppModel) -> MenuBarSummary.ModelRow? { rows.first { $0.model == model } }
        #expect(row(.gemma4_12b)?.detail == "Loaded · \(Self.memory(.gemma4_12b))")
        #expect(row(.gemma4_12b)?.isResident == true)
        #expect(row(.gemma4_12b)?.isEnabled == false, "already resident")
        #expect(row(.swiftQwen4)?.detail == "Fits · \(Self.memory(.swiftQwen4))")
        #expect(row(.minicpm5_15b)?.detail == "Not installed")
        #expect(row(.minicpm5_15b)?.isEnabled == false)

        let small = Self.summary(EngineServiceStatus(phase: .ready, residentModel: .gemma4_12b), memory: Self.memory16)
            .modelRows.first { $0.model == .swiftQwen4 }
        #expect(small?.detail == "Too large for this Mac")
        #expect(small?.isEnabled == false, "no Swift-Qwen4 on a 16 GB Mac (L4)")
    }

    @Test func downloadsListRunningPausedAndFailed() {
        let paused = TransferProgress(completedBytes: 1_000_000_000, totalBytes: FixtureModelLibrary.miniBytes)
        let running = TransferProgress(completedBytes: FixtureModelLibrary.swiftBytes / 2, totalBytes: FixtureModelLibrary.swiftBytes)
        let entries = FixtureModelLibrary(mini: .paused(paused), swift: .downloading(running)).entries
        let summary = Self.summary(.empty, entries: entries)
        #expect(summary.downloads == ["MiniCPM5 15B paused · \(MenuBarSummary.transfer(paused))",
                                      "Swift-Qwen4 35B · 50% · \(MenuBarSummary.transfer(running))"])
        let failed = FixtureModelLibrary(mini: .downloadFailed("The network went away."), swift: .ready).entries
        #expect(Self.summary(.empty, entries: failed).downloads == ["MiniCPM5 15B didn't download: The network went away."])
    }

    /// The model follows the engine's status and asks the engine to unload;
    /// it never loads anything on its own.
    @Test func modelFollowsTheEngineAndUnloads() async throws {
        let engine = ScriptedEngineService(status: EngineServiceStatus(phase: .ready, residentModel: .gemma4_12b))
        let model = MenuBarModel(engine: engine, physicalMemory: Self.memory32)
        let task = Task { await model.run() }
        defer { task.cancel() }
        try await waitUntil { model.options.count == AppModel.engineModels.count }
        #expect(model.summary(entries: [], idleUnloadMinutes: 10).headline == "Gemma 4 12B · Loaded")
        #expect(engine.requests.isEmpty)

        engine.setStatus(EngineServiceStatus(phase: .loading, targetModel: .minicpm5_15b))
        try await waitUntil { model.status.phase == .loading }
        #expect(model.options.first { $0.model == .minicpm5_15b }?.availability == .loading)

        engine.setStatus(EngineServiceStatus(phase: .ready, residentModel: .minicpm5_15b))
        model.unload()
        try await waitUntil { model.status.phase == .empty }
        #expect(model.summary(entries: [], idleUnloadMinutes: 10).headline == "No model in memory")
    }

    private func waitUntil(_ condition: @escaping () -> Bool) async throws {
        for _ in 0..<200 {
            if condition() { return }
            try await Task.sleep(for: .milliseconds(10))
        }
        Issue.record("condition not met")
    }
}
