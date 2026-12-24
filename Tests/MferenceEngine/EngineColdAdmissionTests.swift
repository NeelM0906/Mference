import Testing
import Mference
@testable import MferenceEngine

@Suite("Deferred context admission")
struct EngineColdAdmissionTests {
    private enum ClientError: Error, Equatable { case insufficientMemory }

    private struct Backend: EngineBackend {
        let fake = FakeEngineBackend(engine: .llamaCpp)
        let unloading = FakeEngineLatch()
        let finishUnload = FakeEngineLatch()
        var engine: EngineKind { .llamaCpp }

        func load(_ descriptor: EngineModelDescriptor, options: EngineLoadOptions) async throws -> any EngineModel {
            let model = try await fake.load(descriptor, options: options)
            return DeferredModel(model: model, backend: self)
        }
    }

    /// The model can be explicitly loaded before its first context exists.
    private actor DeferredModel: EngineColdContextModel {
        nonisolated let descriptor: EngineModelDescriptor
        nonisolated let traits: EngineModelTraits
        let model: any EngineModel
        let backend: Backend
        private var ready = false
        private(set) var requiresColdUnload = false

        init(model: any EngineModel, backend: Backend) {
            descriptor = model.descriptor
            traits = model.traits
            self.model = model
            self.backend = backend
        }

        func prepare(_ request: EngineRequest) async throws -> EnginePreparedPrompt {
            if request.maximumCompletionTokens == 32 {
                if !ready { requiresColdUnload = true }
                throw LlamaBackendError.memoryUnavailable
            }
            let result = try await model.prepare(request)
            ready = true
            requiresColdUnload = false
            return result
        }

        func generate(_ prepared: EnginePreparedPrompt,
                      onEvent: @escaping @Sendable (EngineEvent) -> Void) async throws -> EngineCompletion {
            try await model.generate(prepared, onEvent: onEvent)
        }

        func unload() async {
            backend.unloading.open()
            try? await backend.finishUnload.wait()
            await model.unload()
        }
    }

    private static let denied = EngineRequest(
        messages: [MFTokenizer.Message(role: .user, content: "Hello")], maximumCompletionTokens: 32)
    private static let small = EngineRequest(
        messages: [MFTokenizer.Message(role: .user, content: "Hello")], maximumCompletionTokens: 4)

    private static func host(_ slot: EngineProductSlot, _ backend: Backend) -> EngineHost {
        let descriptor = FakeEngineBackend.descriptor(id: "m", engine: .llamaCpp, product: slot)
        return EngineHost(catalog: EngineCatalog(models: [descriptor]), backends: [backend])
    }

    @Test(arguments: EngineProductSlot.shipping)
    func firstDenialReleasesWeightsBeforeReportingFailure(_ slot: EngineProductSlot) async throws {
        let backend = Backend()
        backend.finishUnload.open()
        let host = Self.host(slot, backend)
        try await host.load("m")
        await #expect(throws: LlamaBackendError.memoryUnavailable) {
            try await host.generate(modelID: "m", request: Self.denied, onEvent: { _ in })
        }
        #expect(host.status.phase == .empty)
        #expect(host.status.residentModelID == nil)
        #expect(host.status.targetModelID == nil)
        #expect(host.status.activeRequests == 0)
        #expect(backend.fake.journal.liveModels == 0)
        await host.shutdown()
        #expect(backend.fake.journal.entries.count(of: .unloaded("m")) == 1)
    }

    @Test func wrappedErrorHoldsGateThroughUnloadBeforeRetry() async throws {
        let backend = Backend()
        defer { backend.finishUnload.open() }
        let host = Self.host(.swiftQwen4, backend)
        let completed = FakeEngineLatch()
        let first = Task<Void, Error> {
            defer { completed.open() }
            try await host.withModel("m") { model in
                do { _ = try await model.prepare(Self.denied) }
                catch { throw ClientError.insufficientMemory }
            }
        }
        try await eventually("cold release starts") { backend.unloading.isOpen || completed.isOpen }
        #expect(backend.unloading.isOpen)
        #expect(!completed.isOpen)
        #expect(host.status.phase == .unloading)
        let next = Task {
            try await host.generate(modelID: "m", request: Self.small, onEvent: { _ in })
        }
        if backend.unloading.isOpen {
            try await eventually("same ID retry queues") { host.status.queuedRequests == 1 }
            #expect(backend.fake.journal.entries.count(of: .loadStarted("m")) == 1)
        }
        backend.finishUnload.open()
        await #expect(throws: ClientError.insufficientMemory) { try await first.value }
        _ = try await next.value
        let entries = backend.fake.journal.entries
        #expect(entries.count(of: .loadStarted("m")) == 2)
        let release = try #require(entries.firstIndex(of: .unloaded("m")))
        let reload = try #require(entries.lastIndex(of: .loadStarted("m")))
        #expect(release < reload)
        #expect(backend.fake.journal.maxLiveModels == 1)
        #expect(host.status.residentModelID == "m")
        await host.shutdown()
    }

    @Test func caughtDenialAlsoUnloadsUnlessAContextWasRecovered() async throws {
        let backend = Backend()
        backend.finishUnload.open()
        let host = Self.host(.minicpm5_15b, backend)
        try await host.withModel("m") { model in
            _ = try? await model.prepare(Self.denied)
        }
        #expect(host.status.phase == .empty)
        try await host.withModel("m") { model in
            _ = try? await model.prepare(Self.denied)
            _ = try await model.prepare(Self.small)
        }
        #expect(host.status.residentModelID == "m")
        #expect(backend.fake.journal.entries.count(of: .unloaded("m")) == 1)
        await host.shutdown()
    }

    @Test func cancellingAfterAColdDenialStillReleasesBeforeReturning() async throws {
        let backend = Backend()
        backend.finishUnload.open()
        let host = Self.host(.swiftQwen4, backend)
        let begun = FakeEngineLatch()
        let waitForCancellation = FakeEngineLatch()
        let pending = Task<Void, Error> {
            try await host.withModel("m") { model in
                _ = try? await model.prepare(Self.denied)
                begun.open()
                try await waitForCancellation.wait()
            }
        }
        try await begun.wait()
        await host.cancelActiveRequest()
        await #expect(throws: CancellationError.self) { try await pending.value }
        #expect(host.status.phase == .empty)
        #expect(backend.fake.journal.liveModels == 0)
        #expect(backend.fake.journal.entries.count(of: .unloaded("m")) == 1)
        await host.shutdown()
    }

    @Test func growthAndClientFailuresPreserveAWorkingContext() async throws {
        let backend = Backend()
        backend.finishUnload.open()
        let host = Self.host(.gemma4_12b, backend)
        _ = try await host.generate(modelID: "m", request: Self.small, onEvent: { _ in })
        await #expect(throws: LlamaBackendError.memoryUnavailable) {
            try await host.generate(modelID: "m", request: Self.denied, onEvent: { _ in })
        }
        await #expect(throws: CancellationError.self) {
            try await host.withModel("m") { _ -> Void in throw CancellationError() }
        }
        _ = try await host.generate(modelID: "m", request: Self.small, onEvent: { _ in })
        #expect(host.status.residentModelID == "m")
        #expect(backend.fake.journal.entries.count(of: .loadStarted("m")) == 1)
        #expect(!backend.unloading.isOpen)
        await host.shutdown()
    }
}
