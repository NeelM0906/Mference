import Foundation
@testable import MferenceAppCore
@testable import MferenceAppUI
import SwiftData
import Testing

@MainActor
@Suite struct ErrorRetryModel68Tests {
    @Test(arguments: ["retained", "fresh", "stored"], [false, true])
    func aBusyRetryBelongsToItsDisplayedModel(_ action: String, _ readOnly: Bool) async throws {
        let container = try AppModelContainer.inMemory()
        let store = ConversationStore(container: container)
        let notes = NoteStore(container: container, attachments: .temporary(), speech: FakeSpeechService())
        let service = ScriptedEngineService(options: [
            ModelOption(model: .gemma4_12b, availability: .ready, contextLength: 8192),
            ModelOption(model: .minicpm5_15b, availability: .ready, contextLength: 8192)
        ], replies: [.init(content: "", error: .busy)])
        let chat = ChatViewModel(service: service, store: store,
            toolSettings: ToolSettings(store: InMemorySettingsStore()), plugins: [NoteChangePlugin(notes: notes)])
        chat.start()
        defer { chat.stopObserving() }
        let deadline = ContinuousClock.now + .seconds(5)
        while chat.isReadingFirstModelList, ContinuousClock.now < deadline {
            try await Task.sleep(for: .milliseconds(5))
        }
        try #require(!chat.isReadingFirstModelList)
        chat.selectModel(.gemma4_12b)
        chat.draft = "Create a note titled Supplies with text Pens."
        chat.send()
        await chat.waitUntilIdle()
        try #require(service.requests.count == 1 && service.requests.first?.model == .gemma4_12b)
        let error = try #require(chat.errorMessage)
        let conversation = try #require(chat.selectedConversation)
        let tail = try #require(conversation.orderedMessages.last?.id)
        chat.setPermissionMode(.allowChanges)
        let retained = try #require(ErrorLine.retryAction(for: chat, error: error))
        chat.draft = "Unsent revision"
        if action == "stored" {
            // Synthetic split between the picker and the target that answer(in:) reads.
            try store.update(conversation) { $0.model = .minicpm5_15b }
            try #require(chat.model == .gemma4_12b)
            #expect(ErrorLine.retryAction(for: chat, error: error) == nil)
        } else {
            chat.selectModel(.minicpm5_15b)
            try #require(chat.model == .minicpm5_15b)
        }
        try #require(conversation.model == .minicpm5_15b && chat.selectedID == conversation.id)
        try #require(conversation.orderedMessages.last?.id == tail && chat.messages.last?.id == tail)
        try #require(chat.errorMessage == error && chat.canRetryAfterError && chat.canRequestReply)
        try #require(service.requests.count == 1)
        let activate: () -> Void
        if action == "fresh" {
            activate = try #require(ErrorLine.retryAction(for: chat, error: error))
        } else {
            activate = retained
        }
        if readOnly { chat.setPermissionMode(.readOnly) }
        let call = ToolCall(id: "one", name: "create_note",
                            arguments: .object(["title": .string("Supplies"), "text": .string("Pens")]),
                            argumentsJSON: #"{"title":"Supplies","text":"Pens"}"#)
        service.enqueue(.init(content: "", toolCalls: [call]))
        service.enqueue(.init(content: "End of scripted reply."))
        activate()
        let end = ContinuousClock.now + .seconds(3)
        while chat.isGenerating && chat.toolApprovals.pending.isEmpty && ContinuousClock.now < end {
            try await Task.sleep(for: .milliseconds(5))
        }
        if chat.isGenerating {
            Issue.record("Unexpected approval or unfinished scripted answer")
            chat.stop()
        }
        await chat.waitUntilIdle()
        let dispatched = service.requests.dropFirst().map(\.model)
        let titles = try notes.notes(in: .all).map(\.title)
        #expect(chat.draft == "Unsent revision")
        if readOnly { #expect(titles.isEmpty) }
        if action == "fresh" {
            // Both a successful note and a Read only refusal have a tool-result round.
            #expect(dispatched == [.minicpm5_15b, .minicpm5_15b])
            #expect(service.requests.last?.turns.last(where: { $0.role == .tool }) != nil)
            #expect(chat.errorMessage == nil)
            if !readOnly { #expect(titles == ["Supplies"]) }
        } else {
            #expect(dispatched.isEmpty)
            #expect(titles.isEmpty)
            #expect(chat.errorMessage == error)
            #expect(conversation.orderedMessages.last?.id == tail)
        }
    }
}
