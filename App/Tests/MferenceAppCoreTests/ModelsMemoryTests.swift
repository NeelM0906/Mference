import Foundation
@testable import MferenceAppCore
import MferenceEngine
import Testing

/// Exercise app policy with simulated physical memory and a scripted host.
/// Passing these tests does not qualify a Mac for actual inference.
@Suite struct ModelsMemoryTests {
    static let tiers: [UInt64] = [8, 16, 24, 32]

    static func allowed(at gigabytes: UInt64) -> [AppModel] {
        switch gigabytes {
        case ..<8: []
        case ..<16: [.k2Horizon_3_7b]
        case ..<32: [.gemma4_12b, .minicpm5_15b, .k2Horizon_3_7b]
        default: [.gemma4_12b, .minicpm5_15b, .swiftQwen4, .k2Horizon_3_7b, .museGlimmer30B]
        }
    }

    @Test(arguments: tiers)
    func thePickerUsesThePinnedRuntimeFootprints(_ gigabytes: UInt64) throws {
        let fit = MemoryFit(physicalMemory: gigabytes << 30)
        for model in AppModel.engineModels {
            let slot = try #require(EngineProductSlot(modelID: model.modelID))
            let bytes = try #require(DownloadSource.product[model]?.totalBytes)
            let estimate = try #require(slot.estimatedResidentBytes(
                installBytes: bytes, contextTokens: 32_768))
            #expect(fit.estimatedResidentBytes(model, sizeBytes: bytes) == estimate)
            #expect(AppServices.previewSize(model) == bytes)
            let allowed = Self.allowed(at: gigabytes).contains(model)
            #expect(fit.isOffered(model) == allowed)
            let expectedVerdict: MemoryFit.Verdict = !allowed ? .tooLarge
                : (model == .k2Horizon_3_7b && gigabytes == 8 ? .tight : .fits)
            #expect(fit.verdict(for: model, sizeBytes: bytes) == expectedVerdict)
            #expect(fit.missingModelReason(model) == slot.memoryFloorReason(physicalMemory: fit.physicalMemory))
        }
    }

    @Test(arguments: AppModel.engineModels)
    func floorsAreInclusiveAndDoNotRoundUp(_ model: AppModel) {
        let gigabytes: UInt64 = [.swiftQwen4, .museGlimmer30B].contains(model) ? 32 : model == .k2Horizon_3_7b ? 8 : 16
        let floor = gigabytes << 30
        #expect(!MemoryFit(physicalMemory: floor - 1).isOffered(model))
        #expect(MemoryFit(physicalMemory: floor).isOffered(model))
    }

    @Test(arguments: tiers)
    @MainActor func anInstalledModelStillNeedsEnoughMemory(_ gigabytes: UInt64) async throws {
        let memory = gigabytes << 30
        let allowed = Self.allowed(at: gigabytes)
        let harness = Harness(installed: AppModel.engineModels, physicalMemory: memory)
        let service = harness.service
        let picker = ModelPickerModel(engine: service, selected: .gemma4_12b, physicalMemory: memory)
        await picker.refresh()
        #expect(picker.rows.filter(\.isSelectable).map(\.model) == allowed)
        #expect(await service.everydayModel()?.model == allowed.first)
        for model in AppModel.engineModels where !allowed.contains(model) {
            let row = try #require(picker.row(for: model))
            let reason = try #require(EngineService.memoryGateReason(model, physicalMemory: memory))
            #expect(row.state == .needsMoreMemory(reason: reason))
            #expect(!picker.select(model))
            let error = EngineServiceError.notInstalled(model: model.name, reason: reason)
            await #expect(throws: error) { try await service.load(model) }
            await #expect(throws: error) {
                _ = try await collect(service.generate(model: model, turns: hello, options: GenerationOptions()))
            }
        }
        #expect(harness.counter.count == 0)
        #expect(harness.journal.entries.isEmpty)
        for model in allowed {
            #expect(picker.select(model, warm: false))
            try await service.load(model)
            #expect(service.status.residentModel == model)
        }
        await service.shutdown()
    }

    @Test(arguments: tiers)
    @MainActor func aStaleApprovalCannotBypassMemoryPolicy(_ gigabytes: UInt64) async throws {
        let fit = MemoryFit(physicalMemory: gigabytes << 30)
        let destination = temporaryDirectory()
        defer { try? FileManager.default.removeItem(at: destination) }
        let manager = DownloadManager(destination: destination, allowedHosts: [],
                                      policy: .init(memoryFit: fit), availableBytes: { _ in 0 })
        let engine = AppServices.fakeEngine(installed: [], physicalMemory: fit.physicalMemory)
        let library = ModelLibrary(engine: engine, downloads: manager,
                                   settings: AppSettings(store: InMemorySettingsStore()), memoryFit: fit)
        await library.refresh()
        for model in AppModel.engineModels {
            let row = try #require(library.row(for: model))
            let source = try #require(DownloadSource.product[model])
            if Self.allowed(at: gigabytes).contains(model) {
                #expect(row.fit == (model == .k2Horizon_3_7b && gigabytes == 8 ? .tight : .fits))
                #expect(library.downloadSource(for: model) == source)
                #expect(row.state == .downloadable)
                continue
            }
            let reason = try #require(fit.notOfferedReason(model))
            #expect(row.state == .notOffered(reason: reason))
            #expect(row.fit == .tooLarge)
            #expect(library.downloadSource(for: model) == nil)
            await #expect(throws: DownloadError.notOffered(reason)) {
                try await manager.download(DownloadApproval(confirming: source))
            }
        }
        #expect(try FileManager.default.contentsOfDirectory(atPath: destination.path).isEmpty)
        await engine.shutdown()
    }
}
