import Foundation
@testable import MferenceAppCore
@testable import MferenceAppUI
import SwiftData
import Testing

@MainActor
@Suite struct OversizeNotice69Tests {
    @Test(arguments: ["saved", "restored"])
    func theNoticeAndRetryStayWithTheRightModel(_ state: String) async throws {
        let options = AppModel.engineModels.map { model in
            if let reason = EngineService.memoryGateReason(model, physicalMemory: 16 << 30) {
                return ModelOption(model: model, availability: .notInstalled(reason: reason), isMemoryLimited: true)
            }
            return ModelOption(model: model, availability: .ready,
                               contextLength: model == .gemma4_12b ? 4096 : 16384)
        }
        var failure = ScriptedEngineService.Reply(content: "", error: .requestTooLarge("Synthetic limit."))
        failure.updates = [.prepared(promptTokens: 4119, window: 4096)]
        let engine = ScriptedEngineService(options: options, replies: [failure])
        let container = try AppModelContainer.inMemory()
        let store = ConversationStore(container: container)
        store.context.autosaveEnabled = false
        let notes = NoteStore(container: container, attachments: .temporary(), speech: FakeSpeechService())
        let chat = ChatViewModel(service: engine, store: store,
            toolSettings: ToolSettings(store: InMemorySettingsStore()), plugins: [NoteChangePlugin(notes: notes)])
        chat.start()
        defer { chat.stopObserving() }
        let deadline = ContinuousClock.now + .seconds(5)
        while chat.isReadingFirstModelList, ContinuousClock.now < deadline {
            try await Task.sleep(for: .milliseconds(5))
        }
        try #require(!chat.isReadingFirstModelList)
        chat.selectModel(.gemma4_12b)
        let url = FileManager.default.temporaryDirectory.appending(path: UUID().uuidString + ".txt")
        defer { try? FileManager.default.removeItem(at: url) }
        let file = "Inventory-9531\n" + String(repeating: "stock ", count: 2600)
        try file.write(to: url, atomically: true, encoding: .utf8)
        chat.attach([url])
        await chat.waitForAttachments()
        chat.draft = "Create a note titled Supplies with text Pens"
        try #require(chat.canSend)
        chat.send()
        await chat.waitUntilIdle()
        let saved = try #require(chat.selectedConversation)
        let question = try #require(chat.messages.last)
        let notice = try #require(chat.errorMessage)
        let list = MessageList(model: chat, stepsExpanded: false, harness: nil)
        func retry() -> (() -> Void)? { ErrorLine.retryAction(for: chat, error: notice) }
        func persistedModel() throws -> AppModel? {
            let reader = ConversationStore(context: ModelContext(container))
            return try reader.conversation(id: saved.id)?.model
        }
        try #require(engine.requests.count == 1 && engine.requests.first?.model == .gemma4_12b)
        try #require(question.role == .user && question.attachments.count == 1)
        #expect(notice.contains(AppModel.gemma4_12b.shortName))
        #expect(notice.contains("smaller attachment"))
        #expect(retry() == nil && list.retryAction(for: question) == nil)
        chat.draft = "Unsent edit"
        chat.setPermissionMode(.allowChanges)
        let call = ToolCall(id: "one", name: "create_note",
                            arguments: .object(["title": .string("Supplies"), "text": .string("Pens")]),
                            argumentsJSON: #"{"title":"Supplies","text":"Pens"}"#)
        engine.enqueue(.init(content: "", toolCalls: [call]))
        engine.enqueue(.init(content: "Finished."))
        chat.selectModel(.minicpm5_15b)
        try #require(chat.model == .minicpm5_15b && chat.canRequestReply)
        #expect(chat.errorMessage == notice && !notice.contains(AppModel.minicpm5_15b.shortName))
        #expect(list.retryAction(for: question) == nil)
        #expect(chat.modelNote == nil)
        if state == "restored" {
            let old = try #require(retry())
            // Simulate restoring the saved choice after the error action was rendered.
            try store.update(saved) { $0.model = .gemma4_12b }
            #expect(chat.canRetryAfterError && retry() == nil)
            old()
            try #require(!chat.isGenerating)
            #expect(engine.requests.count == 1)
            #expect(try notes.notes(in: .all).isEmpty)
            chat.selectModel(.minicpm5_15b)
        }
        try #require(chat.model == .minicpm5_15b && saved.model == .minicpm5_15b)
        #expect(try persistedModel() == .minicpm5_15b)
        try #require(chat.errorMessage == notice && chat.canRetryAfterError && engine.requests.count == 1)
        let current = try #require(retry())
        current()
        let end = ContinuousClock.now + .seconds(3)
        while chat.isGenerating && chat.toolApprovals.pending.isEmpty && ContinuousClock.now < end {
            try await Task.sleep(for: .milliseconds(5))
        }
        if chat.isGenerating {
            Issue.record("Unexpected approval or unfinished scripted reply")
            chat.stop()
        }
        await chat.waitUntilIdle()
        #expect(engine.requests.map(\.model) == [.gemma4_12b, .minicpm5_15b, .minicpm5_15b])
        #expect(try notes.notes(in: .all).map(\.title) == ["Supplies"])
        #expect(chat.errorMessage == nil && chat.draft == "Unsent edit")
        #expect(saved.orderedMessages.filter { $0.role == .user }.map(\.id) == [question.id])
        #expect(try persistedModel() == .minicpm5_15b)
    }
}
