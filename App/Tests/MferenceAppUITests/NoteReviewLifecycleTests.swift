import Foundation
@testable import MferenceAppCore
@testable import MferenceAppUI
import SwiftData
import Testing

@MainActor
@Suite struct NoteReviewLifecycleTests {
    // Interpose at the first scripted content update. Delivery cannot reach
    // .completed until the local change has committed. No sleeps or races.
    private struct Interruptible: EngineServicing {
        let base: ScriptedEngineService
        let change: @MainActor @Sendable () async throws -> Void
        var status: EngineServiceStatus { base.status }
        func statusUpdates() -> AsyncStream<EngineServiceStatus> { base.statusUpdates() }
        func models() async -> [ModelOption] { await base.models() }
        func refreshCatalog() async { await base.refreshCatalog() }
        func load(_ model: AppModel) async throws { try await base.load(model) }
        func unload() async throws { try await base.unload() }
        func cancelActiveGeneration() async { await base.cancelActiveGeneration() }
        func shutdown() async { await base.shutdown() }

        func generate(model: AppModel, turns: [ChatTurn], options: GenerationOptions) -> GenerationStream {
            let stream = base.generate(model: model, turns: turns, options: options)
            return GenerationStream { continuation in
                Task {
                    do {
                        var first = true
                        for try await update in stream {
                            try Task.checkCancellation()
                            if case .content = update, first {
                                first = false
                                try await change()
                            }
                            continuation.yield(update)
                        }
                        continuation.finish()
                    } catch { continuation.finish(throwing: error) }
                }
            }
        }
    }

    @MainActor private final class Fixture {
        let engine = ScriptedEngineService()
        let chat: ChatViewModel
        let notes: NoteStore

        init(_ container: ModelContainer, settings: InMemorySettingsStore = InMemorySettingsStore(),
             change: (@MainActor @Sendable () async throws -> Void)? = nil) {
            notes = NoteStore(container: container, attachments: .temporary(), speech: FakeSpeechService())
            let service: any EngineServicing
            if let change { service = Interruptible(base: engine, change: change) }
            else { service = engine }
            chat = ChatViewModel(service: service, store: ConversationStore(container: container),
                                 toolSettings: ToolSettings(store: settings))
        }

        func prepare() async throws -> [ReviewExcerpt] {
            for line in ["Gate east is booked", "Gate south is closed"] {
                try notes.createNote(title: "Hall", body: [
                    .paragraph(runs: [TextRun(line)]), .paragraph(runs: [TextRun("UNSELECTED-LINE")])
                ])
            }
            let hits = try await notes.reviewExcerpts("Gate")
            try #require(hits.count == 2)
            try #require(SourceReview.prepare(chat, goal: "Which gate?", original: nil, selected: hits, store: notes))
            return hits
        }

        func reply(_ text: String = "Check [Source 1, Source 2].", retry: Bool = false) async throws -> ChatMessageItem {
            let count = engine.requests.count
            engine.enqueue(.init(content: text))
            if retry { chat.regenerate() } else { chat.send() }
            await chat.waitUntilIdle()
            try #require(chat.errorMessage == nil && engine.requests.count == count + 1)
            let answer = try #require(chat.messages.last)
            try #require(answer.role == .assistant && answer.finish == .stop && answer.content == text)
            #expect(answer.citations.isEmpty && chat.toolApprovals.pending.isEmpty)
            return answer
        }

        func checkRequest(_ draft: String) throws {
            let request = try #require(engine.requests.last)
            try #require(request.turns.map(\.role) == [.system, .user])
            let sent = try #require(request.turns.last?.content)
            #expect(sent.utf8.elementsEqual(draft.utf8))
            let bytes = request.turns.compactMap(\.content).joined()
            for other in ["UNSELECTED-LINE", "OTHER-FILE", "OTHER-DRAFT", "NEW-TEXT"] {
                #expect(!bytes.contains(other))
            }
            #expect(chat.isPrivate && !chat.webEnabled && !chat.filesEnabled && chat.permissionMode == .readOnly)
        }
    }

    @MainActor private final class Action {
        var run: (@MainActor () async throws -> Void)?
        var completed = false
        func perform() async throws {
            let operation = try #require(run)
            run = nil
            try await operation()
            completed = true
        }
    }

    @Test(arguments: ["edit", "delete", "replace"])
    func aChangedSourceBeforeCompletionCannotPublishABinding(_ mode: String) async throws {
        let action = Action()
        let f = Fixture(try AppModelContainer.inMemory(), change: { try await action.perform() })
        let selected = try await f.prepare()
        let draft = f.chat.draft
        let id = selected[1].hit.noteID
        action.run = { [weak f] in
            let current = try #require(f)
            try #require(current.chat.isGenerating && current.engine.requests.count == 1)
            let old = try #require(try current.notes.note(id: id))
            if mode == "edit" {
                try current.notes.save(.titled("Hall", body: [.paragraph(runs: [TextRun("NEW-TEXT")])]), to: old)
            } else {
                if mode == "replace" {
                    let copy = try current.notes.duplicate(old)
                    try #require(copy.id != old.id && copy.bodyJSON == old.bodyJSON)
                }
                try current.notes.moveToTrash(old)
                try await current.notes.deletePermanently(old)
            }
        }
        let answer = try await f.reply()
        try #require(action.completed)
        try f.checkRequest(draft)
        let chat = try #require(f.chat.selectedConversation)
        let saved = try #require(chat.recordJSON)
        let record = try JSONDecoder().decode(ChatRecord.self, from: saved)
        #expect(record.noteReview == nil && f.chat.chatRecords[chat.id]?.noteReview == nil)
        #expect(ReviewInspection.groups(answer, in: f.chat).isEmpty)
        #expect(chat.orderedMessages.first?.content == draft)
    }

    @Test func aLookalikeCannotReplaceADeletedSourceAcrossRelaunchOrRetry() async throws {
        let root = FileManager.default.temporaryDirectory.appending(path: UUID().uuidString)
        defer { try? FileManager.default.removeItem(at: root) }
        let url = root.appending(path: "review.store")
        let settings = InMemorySettingsStore()
        let id: UUID, originalID: UUID, draft: String
        do {
            let f = Fixture(try AppModelContainer.make(at: url), settings: settings)
            let selected = try await f.prepare()
            draft = f.chat.draft
            let answer = try await f.reply()
            id = try #require(f.chat.selectedID)
            originalID = answer.id
            var inspection = ReviewInspection()
            inspection.confirm([1, 2], for: answer, in: f.chat, notes: f.notes)
            try #require(inspection.excerpts(answer, in: f.chat, notes: f.notes)?.count == 2)
            let source = try #require(try f.notes.note(id: selected[1].hit.noteID))
            let copy = try f.notes.duplicate(source)
            try #require(copy.id != source.id && copy.bodyJSON == source.bodyJSON)
            try f.notes.moveToTrash(source)
            try await f.notes.deletePermanently(source)
            #expect(inspection.excerpts(answer, in: f.chat, notes: f.notes) == nil)
        }
        do {
            let f = Fixture(try AppModelContainer.make(at: url), settings: settings)
            f.chat.select(id)
            let answer = try #require(f.chat.messages.last)
            try #require(answer.id == originalID && f.engine.requests.isEmpty)
            var inspection = ReviewInspection()
            inspection.confirm([1, 2], for: answer, in: f.chat, notes: f.notes)
            #expect(inspection.excerpts(answer, in: f.chat, notes: f.notes) == nil)
            let notes = NotesModel(store: f.notes, speech: FakeSpeechService())
            #expect(!inspection.open(1, for: answer, in: f.chat, notes: notes))
            let replacement = try await f.reply(answer.content, retry: true)
            try f.checkRequest(draft)
            #expect(replacement.id != originalID && ReviewInspection.groups(replacement, in: f.chat).isEmpty)
        }
        let final = Fixture(try AppModelContainer.make(at: url), settings: settings)
        final.chat.select(id)
        let replacement = try #require(final.chat.messages.last)
        #expect(replacement.id != originalID && final.chat.messages.first?.content == draft)
        #expect(final.chat.chatRecords[id]?.noteReview == nil && final.engine.requests.isEmpty)
        #expect(ReviewInspection.groups(replacement, in: final.chat).isEmpty)
    }

    @Test func aPreviousFileAndASecondReviewKeepSeparateDraftsAndSources() async throws {
        let f = Fixture(try AppModelContainer.inMemory())
        let earlier = try f.chat.store.createConversation(model: .gemma4_12b, isPrivate: true)
        let file = ChatAttachment(filename: "prior.txt", kind: .document, byteCount: 10, text: "OTHER-FILE")
        try f.chat.store.append(to: earlier, role: .user, content: "Read this file.") { $0.attachments = [file] }
        try f.chat.store.append(to: earlier, role: .assistant, content: "File reviewed.")
        f.chat.select(earlier.id)
        f.chat.draft = "OTHER-DRAFT"
        let selected = try await f.prepare()
        let firstDraft = f.chat.draft
        #expect(!SourceReview.prepare(f.chat, goal: "Replace?", original: nil, selected: selected, store: f.notes))
        try #require(f.chat.draft == firstDraft && f.engine.requests.isEmpty)
        let answer = try await f.reply()
        try f.checkRequest(firstDraft)
        var consent = ReviewInspection()
        consent.confirm([1, 2], for: answer, in: f.chat, notes: f.notes)
        try #require(consent.excerpts(answer, in: f.chat, notes: f.notes)?.count == 2)
        f.chat.select(earlier.id)
        #expect(f.chat.draft == "OTHER-DRAFT" && earlier.orderedMessages.first?.attachments == [file])
        #expect(consent.excerpts(answer, in: f.chat, notes: f.notes) == nil)

        // The person explicitly saves the answer as a new note and selects it.
        let saved = try f.notes.createNote(title: "Copy", body: [.paragraph(runs: [TextRun(answer.content)])])
        let hits = try await f.notes.reviewExcerpts("Check")
        try #require(hits.count == 1 && hits[0].hit.noteID == saved.id)
        try #require(SourceReview.prepare(f.chat, goal: "What is quoted?", original: nil, selected: hits, store: f.notes))
        let secondDraft = f.chat.draft
        let next = try await f.reply("Check [Source 1, Source 2].\n\nQuoted [Source 1].")
        try f.checkRequest(secondDraft)
        #expect(secondDraft.contains(answer.content) && !secondDraft.contains("Gate"))
        #expect(ReviewInspection.groups(answer, in: f.chat).isEmpty)
        #expect(ReviewInspection.groups(next, in: f.chat) == [[1]])
        var inspection = ReviewInspection()
        inspection.confirm([1], for: next, in: f.chat, notes: f.notes)
        let rows = try #require(inspection.excerpts(next, in: f.chat, notes: f.notes))
        #expect(rows.map(\.source.hit.noteID) == [saved.id])
        f.chat.select(earlier.id)
        #expect(f.chat.draft == "OTHER-DRAFT" && f.engine.requests.count == 2)
    }
}
