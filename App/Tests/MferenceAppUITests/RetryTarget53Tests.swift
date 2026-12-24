import Foundation
@testable import MferenceAppCore
@testable import MferenceAppUI
import SwiftData
import Testing

@MainActor
@Suite struct RetryTarget53Tests {
    @MainActor private final class Fixture {
        let notes: NoteStore
        let settings = InMemorySettingsStore()
        let engine = ScriptedEngineService()
        let chat: ChatViewModel

        init(_ container: ModelContainer) {
            notes = NoteStore(container: container, attachments: .temporary(), speech: FakeSpeechService())
            chat = ChatViewModel(service: engine, store: ConversationStore(container: container),
                                 toolSettings: ToolSettings(store: settings), plugins: [NoteChangePlugin(notes: notes)])
        }

        func review(_ token: String) async throws -> String {
            try notes.createNote(title: "Marker", body: [.paragraph(runs: [TextRun("The marker is " + token)])])
            let hits = try await notes.reviewExcerpts(token)
            try #require(hits.count == 1)
            try #require(SourceReview.prepare(chat, goal: "Which marker?", original: nil, selected: hits, store: notes))
            return chat.draft
        }

        func removeFailedFile() async throws {
            let text = chat.draft
            chat.attach([URL(filePath: "/synthetic/unsupported.key")])
            let failed = try #require(chat.pendingAttachments.first)
            try #require(!failed.isReading && failed.attachment == nil && !chat.canSend)
            let count = engine.requests.count
            chat.send()
            await chat.waitUntilIdle()
            try #require(engine.requests.count == count && chat.pendingAttachments == [failed])
            chat.removeAttachment(failed.id)
            try #require(chat.pendingAttachments.isEmpty && chat.draft.utf8.elementsEqual(text.utf8))
        }
    }

    @Test(arguments: [false, true])
    func anOlderAnswerCannotRetryALaterWrite(_ retainedButton: Bool) async throws {
        let f = Fixture(try AppModelContainer.inMemory())
        let chat = f.chat
        _ = try await f.review("OpalMarker")
        f.engine.enqueue(.init(content: "OpalMarker [Source 1]."))
        chat.send()
        await chat.waitUntilIdle()
        let id = try #require(chat.selectedID)
        let older = try #require(chat.messages.last)
        try #require(older.role == .assistant && f.engine.requests.first?.options.tools.isEmpty == true)
        let list = MessageList(model: chat, stepsExpanded: false, harness: nil)
        let retained = try #require(list.retryAction(for: older))
        chat.setPermissionMode(.allowChanges)
        f.engine.enqueue(.init(content: "", error: .pressureInterruption))
        chat.draft = "Create a note titled Supplies with text Pens"
        chat.send()
        await chat.waitUntilIdle()
        try #require(chat.canRetryAfterError && chat.messages.last?.role == .user)
        chat.draft = "Unsent next question"
        try await f.removeFailedFile()
        chat.newChat()
        chat.select(id)
        try #require(chat.permissionMode == .allowChanges && chat.draft == "Unsent next question")
        let call = ToolCall(id: "new", name: "create_note",
                            arguments: .object(["title": .string("Supplies"), "text": .string("Pens")]),
                            argumentsJSON: #"{"title":"Supplies","text":"Pens"}"#)
        f.engine.enqueue(.init(content: "", toolCalls: [call]))
        f.engine.enqueue(.init(content: "Done."))
        let before = f.notes.revision
        let current = list.retryAction(for: older)
        #expect(current == nil)
        if retainedButton { retained() } else { current?() }
        func finish() async throws {
            let deadline = ContinuousClock.now + .seconds(3)
            while chat.isGenerating && chat.toolApprovals.pending.isEmpty && ContinuousClock.now < deadline {
                try await Task.sleep(for: .milliseconds(5))
            }
            if chat.isGenerating {
                Issue.record("Unexpected approval or unfinished scripted reply")
                chat.stop()
            }
            await chat.waitUntilIdle()
        }
        try await finish()
        #expect(f.engine.requests.count == 2)
        #expect(f.notes.revision == before)
        #expect(try f.notes.notes(in: .all).map(\.title) == ["Marker"])
        #expect(chat.draft == "Unsent next question")
        guard f.engine.requests.count == 2 else { return }
        // A deliberate retry of the actual unanswered question remains possible.
        let latest = try #require(chat.messages.last)
        try #require(latest.role == .user)
        let retry = try #require(list.retryAction(for: latest))
        retry()
        try await finish()
        #expect(try f.notes.notes(in: .all).filter { $0.title == "Supplies" }.count == 1)
        #expect(chat.draft == "Unsent next question")
    }

    @Test(arguments: [false, true])
    func retryBelongsToTheUnansweredQuestion(_ otherSelection: Bool) async throws {
        let container = try AppModelContainer.inMemory()
        let f = Fixture(container)
        let chat = f.chat
        let original = try await f.review("QuartzMarker")
        try await f.removeFailedFile()
        f.engine.enqueue(.init(content: "", error: .pressureInterruption))
        chat.send()
        await chat.waitUntilIdle()
        let id = try #require(chat.selectedID)
        let question = try #require(chat.messages.last)
        try #require(question.role == .user && chat.messages.count == 1 && chat.canRetryAfterError)
        let list = MessageList(model: chat, stepsExpanded: false, harness: nil)
        #expect(list.retryAction(for: question) == nil) // Error line already offers Try again.
        let draft = "  Hold this for later.\n"
        chat.draft = draft
        if otherSelection {
            _ = try await f.review("BerylMarker")
            f.engine.enqueue(.init(content: "BerylMarker [Source 1]."))
            chat.send()
            await chat.waitUntilIdle()
            chat.draft = "Separate private draft"
        } else {
            chat.newChat()
        }
        chat.select(id)
        try #require(chat.draft == draft && chat.errorMessage == nil)
        let before = f.engine.requests.count
        let retry = try #require(list.retryAction(for: question))
        retry()
        chat.stop() // Cancel before the generation task runs.
        await chat.waitUntilIdle()
        #expect(chat.draft == draft && chat.messages.last?.id == question.id)
        #expect(f.engine.requests.count == before)
        f.engine.enqueue(.init(content: "QuartzMarker [Source 1]."))
        let next = try #require(list.retryAction(for: question))
        next()
        await chat.waitUntilIdle()
        try #require(f.engine.requests.count == before + 1)
        let request = try #require(f.engine.requests.last)
        let user = try #require(request.turns.last { $0.role == .user }?.content)
        #expect(user.utf8.elementsEqual(original.utf8))
        #expect(request.options.tools.isEmpty && chat.toolApprovals.pending.isEmpty)
        #expect(!request.turns.contains { $0.content?.contains("BerylMarker") == true })
        #expect(chat.draft == draft)
        let reopened = ChatViewModel(service: ScriptedEngineService(), store: ConversationStore(container: container),
                                     toolSettings: ToolSettings(store: f.settings), plugins: [NoteChangePlugin(notes: f.notes)])
        reopened.select(id)
        try #require(reopened.messages.count == 2)
        let answer = try #require(reopened.messages.last)
        #expect(answer.content == "QuartzMarker [Source 1].")
        #expect(ReviewInspection.groups(answer, in: reopened).isEmpty)
        #expect(MessageList(model: reopened, stepsExpanded: false, harness: nil).retryAction(for: answer) != nil)
    }
}
