import Foundation
@testable import MferenceAppCore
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

    @Test(arguments: [UInt64(8), 12, 16])
    func aRetiredChatKeepsItsAuthorAndPicksAnEligibleReplacement(_ gib: UInt64) async throws {
        let primary: AppModel = gib < 16 ? .k2Horizon_3_7b : .gemma4_12b
        let container = try AppModelContainer.inMemory()
        let store = ConversationStore(container: container)
        let saved = try store.createConversation(model: .quick)
        try store.append(to: saved, role: .user, content: "Which day?")
        let original = try store.append(to: saved, role: .assistant, content: "Friday", model: .quick)
        let empty = AppServices.fakeEngine(installed: [], physicalMemory: gib << 30)
        let chat = ChatViewModel(service: empty, store: store)
        chat.start()
        chat.select(saved.id)
        try await ChatPipelineTests.waitUntil { !chat.isReadingFirstModelList }
        #expect(chat.model == primary && chat.isModelUnavailable)
        chat.stopObserving()
        await empty.shutdown()

        let reader = ConversationStore(context: ModelContext(container))
        let reopened = try #require(try reader.conversation(id: saved.id))
        #expect(reopened.model == primary)
        #expect(reopened.orderedMessages.last?.id == original.id)
        #expect(reopened.orderedMessages.last?.model == .quick)
        let installed = AppServices.fakeEngine(installed: [primary], physicalMemory: gib << 30)
        let next = ChatViewModel(service: installed, store: reader)
        next.start()
        defer { next.stopObserving() }
        try await ChatPipelineTests.waitUntil { !next.isReadingFirstModelList }
        next.select(reopened.id)
        next.draft = "And next week?"
        #expect(next.model == primary && next.canSend)
        await installed.shutdown()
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

    @Test func loadRefusalAfterModelSelectionKeepsLastPrivateAnswerAndDraft() async throws {
        let container = try AppModelContainer.inMemory()
        let store = ConversationStore(container: container)
        let saved = try store.createConversation(model: .gemma4_12b, isPrivate: true)
        try store.append(to: saved, role: .user, content: "Quote [1] Dispatch.")
        let original = try store.append(to: saved, role: .assistant, content: "ALDER [1]", model: .gemma4_12b)
        let oldID = original.id
        // The catalog and warmup accept the model. Generation fails before
        // the request has even produced a .prepared event.
        var failure = ScriptedEngineService.Reply(content: "", error: .loadFailed("Synthetic allocation refusal"))
        failure.updates = []
        let engine = ScriptedEngineService(replies: [failure])
        let chat = ChatViewModel(service: engine, store: store)
        chat.start()
        defer { chat.stopObserving() }
        try await ChatPipelineTests.waitUntil { !chat.isReadingFirstModelList }
        chat.select(saved.id)
        chat.draft = "Unsent follow-up"
        try #require(chat.canRequestReply && chat.isPrivate)
        chat.regenerate()
        await chat.waitUntilIdle()
        try #require(engine.requests.count == 1 && chat.errorMessage?.contains("Synthetic allocation refusal") == true)
        let sent = try #require(engine.requests.first)
        #expect(sent.options.documentTicket == nil && sent.options.qwenPagingScope == nil)
        #expect(sent.turns.allSatisfy { $0.content?.contains("Unsent follow-up") != true })
        #expect(chat.draft == "Unsent follow-up")
        let other = ModelContext(container)
        let rows = try other.fetch(FetchDescriptor<StoredMessage>(sortBy: [SortDescriptor(\.index)]))
        #expect(rows.map(\.content) == ["Quote [1] Dispatch.", "ALDER [1]"])
        #expect(rows.last?.id == oldID)
        #expect(chat.messages.last?.id == oldID)
    }

    @Test func stoppingBeforeOutputKeepsTheDurableFileAndDoesNotReplaceAnotherDraft() async throws {
        let container = try AppModelContainer.inMemory()
        let store = ConversationStore(container: container)
        let first = try store.createConversation(model: .gemma4_12b, isPrivate: true)
        let other = try store.createConversation(model: .gemma4_12b)
        let question = try store.append(to: first, role: .user, content: "Quote the seal.") {
            $0.attachments = [.init(filename: "dispatch.txt", kind: .document, byteCount: 5, text: "ALDER")]
        }
        let bytes = question.attachmentsJSON
        let old = try store.append(to: first, role: .assistant, content: "Previously sent.", model: .gemma4_12b)
        let oldID = old.id
        let service = ScriptedEngineService(replies: [.init(content: "Replacement", delay: .seconds(30))])
        let chat = ChatViewModel(service: service, store: store)
        chat.select(first.id)
        chat.draft = "Before retry"
        chat.regenerate()
        try await ChatPipelineTests.waitUntil { !service.requests.isEmpty }
        let sent = try #require(service.requests.first)
        #expect(!sent.turns.contains { $0.content?.contains("Previously sent.") == true })
        #expect(sent.turns.contains { $0.content?.contains("ALDER") == true })
        #expect(sent.options.documentTicket == nil && sent.options.qwenPagingScope == nil)
        func snapshot() throws -> ([UUID], Data?) {
            let reader = ModelContext(container)
            let rows = try reader.fetch(FetchDescriptor<StoredMessage>(sortBy: [SortDescriptor(\.index)]))
            return (rows.map(\.id), rows.first?.attachmentsJSON)
        }
        #expect(try snapshot().0 == [question.id, oldID])
        chat.setThinking(false)
        chat.draft = "Edited during retry"
        chat.select(other.id)
        chat.draft = "Other unsent draft"
        chat.stop()
        await chat.waitUntilIdle()
        #expect(chat.selectedID == other.id && chat.messages.isEmpty && chat.draft == "Other unsent draft")
        chat.select(first.id)
        #expect(chat.draft == "Edited during retry" && chat.messages.last?.id == oldID)
        #expect(try snapshot().0 == [question.id, oldID])
        #expect(try snapshot().1 == bytes)
        #expect(chat.thinking == false)
        let data = try #require(first.recordJSON)
        #expect(try JSONDecoder().decode(ChatRecord.self, from: data).thinking == false)
        #expect(service.requests.count == 1)
    }

    @Test(arguments: [false, true])
    func durableReplacementOwnsTheNewTailEvenAfterAStreamFailure(_ fails: Bool) async throws {
        let container = try AppModelContainer.inMemory()
        let store = ConversationStore(container: container)
        let saved = try store.createConversation(model: .gemma4_12b)
        try store.append(to: saved, role: .user, content: "Which day?")
        let old = try store.append(to: saved, role: .assistant, content: "Friday", model: .gemma4_12b)
        let id = old.id
        let service = ScriptedEngineService(replies: [
            .init(content: "Thursday", error: fails ? .generationFailed("Interrupted") : nil)
        ])
        let chat = ChatViewModel(service: service, store: store)
        chat.select(saved.id)
        chat.regenerate()
        chat.draft = "Keep this edit"
        await chat.waitUntilIdle()
        let reader = ModelContext(container)
        let rows = try reader.fetch(FetchDescriptor<StoredMessage>(sortBy: [SortDescriptor(\.index)]))
        #expect(rows.map(\.content) == ["Which day?", "Thursday"])
        #expect(rows.map(\.index) == [0, 1] && rows.last?.id != id)
        #expect(rows.last?.finish == (fails ? ChatFinish.failed : ChatFinish.stop))
        #expect(chat.messages.last?.id == rows.last?.id && chat.draft == "Keep this edit")
    }

    @Test(arguments: [ChatFinish.cancelled, .length])
    func refusedRecoveryRetainsTheOriginalStepsAndReasoning(_ finish: ChatFinish) async throws {
        let store = ConversationStore(container: try AppModelContainer.inMemory())
        let saved = try store.createConversation(model: .gemma4_12b)
        try store.append(to: saved, role: .user, content: "What did you find?")
        let old = try store.append(to: saved, role: .assistant, content: "", reasoning: "Original", model: .gemma4_12b) {
            $0.finishRawValue = finish.rawValue
            $0.steps = [.search("project", results: 2)]
        }
        let id = old.id
        let service = ScriptedEngineService(loadFailures: [.gemma4_12b: "Synthetic refusal"])
        let chat = ChatViewModel(service: service, store: store)
        chat.select(saved.id)
        if finish == .cancelled { chat.answerFromGathered() } else { chat.answerNow() }
        await chat.waitUntilIdle()
        try #require(service.requests.count == 1)
        let reader = ModelContext(store.container)
        let rows = try reader.fetch(FetchDescriptor<StoredMessage>(sortBy: [SortDescriptor(\.index)]))
        #expect(rows.last?.id == id && rows.last?.finish == finish)
        #expect(rows.last?.reasoning == "Original" && rows.last?.steps == [.search("project", results: 2)])
        #expect(chat.messages.last?.id == id)
    }

    @Test func failedOffscreenRetryLeavesTheQueueAndDiskAnswerAlone() async throws {
        let root = FileManager.default.temporaryDirectory.appending(path: UUID().uuidString)
        defer { try? FileManager.default.removeItem(at: root) }
        let file = root.appending(path: "Mference.store")
        let chatID: UUID
        let answerID: UUID
        let recordBytes: Data
        do {
            let store = ConversationStore(container: try AppModelContainer.make(at: file))
            let saved = try store.createConversation(model: .gemma4_12b, isPrivate: true)
            let other = try store.createConversation(model: .gemma4_12b)
            chatID = saved.id
            let question = try store.append(to: saved, role: .user, content: "Quote the dispatch.") {
                $0.attachments = [.init(filename: "dispatch.txt", kind: .document, byteCount: 5, text: "ALDER")]
            }
            let old = try store.append(to: saved, role: .assistant, content: "ALDER", model: .gemma4_12b)
            answerID = old.id
            var record = ChatRecord()
            record.add("Keep the answer note", after: old.index)
            recordBytes = try #require(record.saved)
            try store.update(saved) { $0.recordJSON = recordBytes }
            let draftFile = root.appending(path: "other.txt")
            try "OTHER-FILE".write(to: draftFile, atomically: true, encoding: .utf8)
            let service = ScriptedEngineService(loadFailures: [.gemma4_12b: "Synthetic refusal"])
            let chat = ChatViewModel(service: service, store: store)
            chat.select(chatID)
            chat.regenerate()
            // No await until after switching. The runner is on the main actor.
            chat.draft = "Queued follow-up"
            try #require(chat.canQueue)
            chat.send()
            chat.draft = "Edited in the first chat"
            chat.select(other.id)
            chat.draft = "Other private text"
            chat.attach([draftFile])
            await chat.waitUntilIdle()
            await chat.waitForAttachments()
            #expect(chat.pendingAttachments.first?.attachment?.text == "OTHER-FILE")
            #expect(service.requests.first?.turns.contains { $0.content?.contains("OTHER-FILE") == true } == false)
            #expect(service.requests.count == 1)
            #expect(chat.selectedID == other.id && chat.messages.isEmpty && chat.errorMessage == nil)
            #expect(chat.draft == "Other private text")
            chat.select(chatID)
            #expect(chat.queueConversationID == chatID && chat.queuedMessages.map(\.text) == ["Queued follow-up"])
            #expect(chat.draft == "Edited in the first chat")
            #expect(chat.messages.map(\.id) == [question.id, answerID])
        }
        let store = ConversationStore(container: try AppModelContainer.make(at: file))
        let reopened = try #require(try store.conversation(id: chatID))
        #expect(reopened.isPrivate && reopened.recordJSON == recordBytes)
        #expect(reopened.orderedMessages.map(\.content) == ["Quote the dispatch.", "ALDER"])
        #expect(reopened.orderedMessages.first?.attachments.first?.text == "ALDER")
        #expect(reopened.orderedMessages.last?.id == answerID)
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
