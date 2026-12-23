import Foundation
import Mference
@testable import MferenceAppCore
import MferenceEngine
import Synchronization
import Testing

@Suite struct PrivatePrefixBridgeTests {
    @Test @MainActor func summaryAndInterruptedRetryStayWithTheirPrivateOwner() async throws {
        let service = ChatBudgetTests.service(context: 0)
        let (chat, _) = try ChatPipelineTests.viewModel(service)
        chat.newChat(isPrivate: true)
        await ChatPipelineTests.ask(chat, "How do trees grow?")
        let owner = try #require(chat.selectedID)
        await ChatPipelineTests.ask(chat, "What about saplings?")
        service.enqueue(.init(content: "", error: .pressureInterruption))
        chat.regenerate()
        await chat.waitUntilIdle()
        try #require(service.requests.count == 3)
        #expect(chat.messages.last?.content == "Sure.")
        chat.summarizeNow()
        await chat.waitUntilIdle()
        let requests = service.requests
        try #require(requests.count == 4)
        #expect(ChatBudgetTests.isSummaryRequest(requests[3].turns))
        for request in requests {
            #expect(request.options.privatePrefixScope == owner)
            #expect(request.options.documentTicket == nil && request.options.qwenPagingScope == nil)
        }
    }

    /// Exercise the production host, including the options → prepared request bridge.
    @Test(arguments: AppModel.engineModels)
    @MainActor func ownerSurvivesTheResidentHost(_ model: AppModel) async throws {
        let backend = RecordingBackend()
        let service = EngineService(discover: { AppServices.fakeCatalog([model]) },
                                    makeHost: { catalog, observer in
            EngineHost(catalog: catalog, backends: [backend], observer: observer)
        }, physicalMemory: AppServices.fakePhysicalMemory)
        let (chat, _) = try ChatPipelineTests.viewModel(service)
        let a = try chat.store.createConversation(model: model, isPrivate: true)
        let b = try chat.store.createConversation(model: model, isPrivate: true)
        for id in [a.id, a.id, b.id] {
            chat.select(id)
            await ChatPipelineTests.ask(chat, "Which leaves change color?")
            #expect(chat.errorMessage == nil)
        }
        for try await _ in service.generate(model: model, turns: [.init(role: .user, content: "Hello")],
                                            options: GenerationOptions()) {}
        await service.shutdown()
        let owners = backend.owners.withLock { $0 }
        #expect(owners == [a.id, a.id, b.id, nil])
        #expect(backend.fake.journal.entries.filter { $0 == .loadFinished(model.modelID) }.count == 1)
    }

    private final class RecordingBackend: EngineBackend {
        let fake = FakeEngineBackend(engine: .llamaCpp)
        let owners = Mutex<[UUID?]>([])
        var engine: EngineKind { fake.engine }
        func load(_ descriptor: EngineModelDescriptor, options: EngineLoadOptions) async throws -> any EngineModel {
            let model = try await fake.load(descriptor, options: options)
            return RecordingModel(base: model, recorder: self)
        }
    }

    private struct RecordingModel: EngineModel {
        let base: any EngineModel
        let recorder: RecordingBackend
        var descriptor: EngineModelDescriptor { base.descriptor }
        var traits: EngineModelTraits { base.traits }

        func prepare(_ request: EngineRequest) async throws -> EnginePreparedPrompt {
            try await base.prepare(request)
        }

        func generate(_ prepared: EnginePreparedPrompt,
                      onEvent: @escaping @Sendable (EngineEvent) -> Void) async throws -> EngineCompletion {
            recorder.owners.withLock { $0.append(prepared.request.privatePrefixScope) }
            #expect(prepared.request.prefixFile == nil && prepared.request.qwenPagingScope == nil)
            return try await base.generate(prepared, onEvent: onEvent)
        }

        func unload() async { await base.unload() }
    }
}
