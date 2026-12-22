import Foundation
import MferenceAppCore
import SwiftData
import Testing

@MainActor
@Suite struct SavedChatAdmissionTests {
    private func service(_ gib: UInt64) -> ScriptedEngineService {
        ScriptedEngineService(options: AppModel.engineModels.map { model in
            if let reason = EngineService.memoryGateReason(model, physicalMemory: gib << 30) {
                return ModelOption(model: model, availability: .notInstalled(reason: reason), isMemoryLimited: true)
            }
            return ModelOption(model: model, availability: .ready)
        })
    }

    @Test(arguments: [UInt64(8), 16, 24])
    func aDeniedRetryPreservesTheSavedAnswer(_ gib: UInt64) async throws {
        let container = try AppModelContainer.inMemory()
        let store = ConversationStore(container: container)
        let saved = try store.createConversation(model: .swiftQwen4)
        try store.append(to: saved, role: .user, content: "Which day?")
        let old = try store.append(to: saved, role: .assistant, content: "Friday", model: .swiftQwen4)
        let oldID = old.id
        let engine = service(gib)
        let chat = ChatViewModel(service: engine, store: store)
        chat.start()
        defer { chat.stopObserving() }
        chat.select(saved.id)
        // No asynchronous option fetch has completed on the main actor yet.
        chat.regenerate()
        #expect(!chat.isGenerating)
        try await ChatPipelineTests.waitUntil { !chat.isReadingFirstModelList }
        chat.draft = "Follow-up"
        #expect(chat.isModelUnavailable)
        #expect(!chat.canSend)
        #expect(chat.modelNote?.contains("32 GB") == true)
        chat.regenerate()
        await chat.waitUntilIdle()
        #expect(engine.requests.isEmpty)
        let other = ModelContext(container)
        let rows = try other.fetch(FetchDescriptor<StoredMessage>(sortBy: [SortDescriptor(\.index)]))
        #expect(rows.map(\.content) == ["Which day?", "Friday"])
        #expect(rows.last?.id == oldID)
        #expect(rows.last?.model == .swiftQwen4)
        #expect(chat.draft == "Follow-up")
        if gib == 8 {
            chat.selectModel(.gemma4_12b)
            #expect(chat.model == .swiftQwen4)
            #expect(saved.model == .swiftQwen4)
            #expect(!chat.canSend)
        } else {
            chat.selectModel(.gemma4_12b)
            #expect(chat.modelNote == nil)
            #expect(chat.canSend)
            #expect(saved.model == .gemma4_12b)
            #expect(saved.orderedMessages.last?.model == .swiftQwen4)
            chat.regenerate()
            await chat.waitUntilIdle()
            #expect(engine.requests.last?.model == .gemma4_12b)
        }
    }

    @Test(arguments: [ChatFinish.length, .cancelled])
    func unavailableRecoveryKeepsPartialResults(_ finish: ChatFinish) async throws {
        let store = ConversationStore(container: try AppModelContainer.inMemory())
        let saved = try store.createConversation(model: .swiftQwen4)
        try store.append(to: saved, role: .user, content: "What was found?")
        try store.append(to: saved, role: .assistant, content: "", reasoning: "Partial", model: .swiftQwen4) {
            $0.finishRawValue = finish.rawValue
            $0.steps = [.search("project", results: 2)]
        }
        let engine = service(24)
        let chat = ChatViewModel(service: engine, store: store)
        chat.start()
        defer { chat.stopObserving() }
        try await ChatPipelineTests.waitUntil { !chat.isReadingFirstModelList }
        chat.select(saved.id)
        #expect(!chat.canAnswerNow)
        #expect(!chat.canAnswerFromGathered)
        chat.answerNow()
        chat.answerFromGathered()
        await chat.waitUntilIdle()
        #expect(engine.requests.isEmpty)
        #expect(saved.orderedMessages.last?.reasoning == "Partial")
        #expect(saved.orderedMessages.last?.finish == finish)
    }

    @Test func aMemoryFloorIsNotReportedAsAnUninstall() async throws {
        let settings = AppSettings(store: InMemorySettingsStore())
        settings.lastChatModel = .swiftQwen4
        let engine = service(16)
        let store = ConversationStore(container: try AppModelContainer.inMemory())
        let chat = ChatViewModel(service: engine, store: store, newChatDefaults: settings)
        chat.start()
        defer { chat.stopObserving() }
        try await ChatPipelineTests.waitUntil { !chat.isReadingFirstModelList }
        #expect(chat.model == .gemma4_12b)
        #expect(chat.modelNote?.contains("32 GB") == true)
        #expect(chat.modelNote?.contains("isn’t installed") == false)
        chat.selectModel(.gemma4_12b)
        chat.selectModel(.swiftQwen4)
        #expect(chat.model == .gemma4_12b)
        #expect(settings.lastChatModel == .gemma4_12b)
        #expect(chat.modelNote?.contains("32 GB") == true)
    }

    @Test func aSupportedSwiftChatCanStillRegenerate() async throws {
        let store = ConversationStore(container: try AppModelContainer.inMemory())
        let saved = try store.createConversation(model: .swiftQwen4)
        try store.append(to: saved, role: .user, content: "Which day?")
        try store.append(to: saved, role: .assistant, content: "Friday", model: .swiftQwen4)
        let engine = service(32)
        let chat = ChatViewModel(service: engine, store: store)
        chat.start()
        defer { chat.stopObserving() }
        try await ChatPipelineTests.waitUntil { !chat.isReadingFirstModelList }
        chat.select(saved.id)
        #expect(chat.modelNote == nil)
        chat.regenerate()
        await chat.waitUntilIdle()
        #expect(engine.requests.last?.model == .swiftQwen4)
    }
}
