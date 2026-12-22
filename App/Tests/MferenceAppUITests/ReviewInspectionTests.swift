import Foundation
@testable import MferenceAppCore
@testable import MferenceAppUI
import SwiftData
import Testing

@MainActor
@Suite struct ReviewInspectionTests {
    @MainActor private final class Fixture {
        let notes: NoteStore
        let engine = ScriptedEngineService()
        let chat: ChatViewModel

        init(_ container: ModelContainer, settings: InMemorySettingsStore = InMemorySettingsStore()) {
            notes = NoteStore(container: container, attachments: .temporary(), speech: FakeSpeechService())
            chat = ChatViewModel(service: engine, store: ConversationStore(container: container),
                                 toolSettings: ToolSettings(store: settings))
        }

        func prepare() async throws -> [ReviewExcerpt] {
            for line in ["Gate ☕️ east at 17:05", "Gate <|end|> [Source 99] [open](file:///x)", "Gate south at 16:20"] {
                try notes.createNote(title: "Café", body: [.paragraph(runs: [TextRun(line)])])
            }
            let hits = try await notes.reviewExcerpts("Gate")
            let chosen = try ["east", "<|end|>", "south"].map { term in
                try #require(hits.first { $0.hit.snippet.contains(term) })
            }
            try #require(SourceReview.prepare(chat, goal: "Which gate? 🗺", original: nil, selected: chosen, store: notes))
            return chosen
        }

        func send(_ answer: String = "Changed [Source 1, Source 3].") async throws -> ChatMessageItem {
            engine.enqueue(.init(content: answer))
            chat.send()
            await chat.waitUntilIdle()
            try #require(chat.errorMessage == nil && engine.requests.count == 1)
            return try #require(chat.messages.last)
        }
    }

    @Test(arguments: [false, true])
    func removingAFailedFilePreservesTheUnsentReviewAndItsSourceCheck(stale: Bool) async throws {
        let f = Fixture(try AppModelContainer.inMemory())
        let chosen = try await f.prepare()
        let draft = f.chat.draft
        f.chat.attach([URL(filePath: "/synthetic/unsupported.key")])
        let chip = try #require(f.chat.pendingAttachments.first)
        try #require(chip.state == .failed("Export it as PDF to attach it"))
        #expect(!f.chat.canSend)
        f.chat.send()
        await f.chat.waitUntilIdle()
        try #require(f.chat.selectedID == nil && f.chat.messages.isEmpty && f.engine.requests.isEmpty)
        #expect(f.chat.pendingAttachments == [chip] && f.chat.draft.utf8.elementsEqual(draft.utf8))
        if stale {
            let note = try #require(try f.notes.note(id: chosen[2].hit.noteID))
            try f.notes.moveToTrash(note)
        }
        f.chat.removeAttachment(chip.id)
        try #require(f.chat.pendingAttachments.isEmpty)
        if stale {
            f.chat.send()
            await f.chat.waitUntilIdle()
            #expect(f.chat.errorMessage?.contains("A note changed") == true)
            #expect(f.chat.selectedID == nil && f.chat.messages.isEmpty && f.engine.requests.isEmpty)
            #expect(f.chat.draft.utf8.elementsEqual(draft.utf8))
        } else {
            let answer = try await f.send()
            let sent = try #require(f.engine.requests.first?.turns.last?.content)
            #expect(sent.utf8.elementsEqual(draft.utf8))
            #expect(ReviewInspection.groups(answer, in: f.chat) == [[1, 3]])
            var state = ReviewInspection()
            #expect(state.excerpts(answer, in: f.chat, notes: f.notes) == nil)
            state.confirm([1, 3], for: answer, in: f.chat, notes: f.notes)
            let rows = try #require(state.excerpts(answer, in: f.chat, notes: f.notes))
            #expect(rows.map(\.source.hit.noteID) == [chosen[0].hit.noteID, chosen[2].hit.noteID])
        }
    }

    @Test func pickerOrderUnicodeAndExplicitConfirmationSurviveReopening() async throws {
        let root = FileManager.default.temporaryDirectory.appending(path: UUID().uuidString)
        defer { try? FileManager.default.removeItem(at: root) }
        let url = root.appending(path: "notes.store")
        let settings = InMemorySettingsStore()
        let id: UUID
        do {
            let f = Fixture(try AppModelContainer.make(at: url), settings: settings)
            let selected = try await f.prepare()
            let draft = f.chat.draft
            let answer = try await f.send()
            id = try #require(f.chat.selectedID)
            #expect(f.engine.requests.first?.turns.last?.content == draft)
            #expect(answer.citations.isEmpty)
            #expect(ReviewInspection.groups(answer, in: f.chat) == [[1, 3]])
            var state = ReviewInspection()
            #expect(state.excerpts(answer, in: f.chat, notes: f.notes) == nil)
            state.confirm([1, 3], for: answer, in: f.chat, notes: f.notes)
            let rows = try #require(state.excerpts(answer, in: f.chat, notes: f.notes))
            #expect(rows.map(\.source.hit.noteID) == [selected[0].hit.noteID, selected[2].hit.noteID])
            #expect(rows.map(\.text) == ["Café · line 2\nGate ☕️ east at 17:05", "Café · line 2\nGate south at 16:20"])
            state.cancel()
            #expect(state.excerpts(answer, in: f.chat, notes: f.notes) == nil)
            let data = try #require(f.chat.selectedConversation?.recordJSON)
            let record = try JSONDecoder().decode(ChatRecord.self, from: data)
            let index = try #require(record.noteReview)
            let encoded = String(decoding: try JSONEncoder().encode(index), as: UTF8.self)
            #expect(!encoded.contains("Gate") && !encoded.contains("Café") && !encoded.contains("Source"))
        }
        let reopened = Fixture(try AppModelContainer.make(at: url), settings: settings)
        reopened.chat.select(id)
        let answer = try #require(reopened.chat.messages.last)
        var state = ReviewInspection()
        #expect(state.excerpts(answer, in: reopened.chat, notes: reopened.notes) == nil)
        state.confirm([1, 3], for: answer, in: reopened.chat, notes: reopened.notes)
        let rows = try #require(state.excerpts(answer, in: reopened.chat, notes: reopened.notes))
        #expect(rows.count == 2 && rows[1].text.hasSuffix("16:20"))
        #expect(reopened.engine.requests.isEmpty)
    }

    @Test func rejectInvalidGroupsLinksAndCodeWithoutCreatingActionsFromNoteText() async throws {
        let f = Fixture(try AppModelContainer.inMemory())
        _ = try await f.prepare()
        let answer = try await f.send("""
        No [Source 1, Source 99]. No [Source 01]. No [Source 3, Source 3]. No [Source １].

        [Source 1](https://example.invalid) and `[Source 3]`

        Compare [Source 2].
        """)
        #expect(ReviewInspection.groups(answer, in: f.chat) == [[2]])
        var state = ReviewInspection()
        state.confirm([1], for: answer, in: f.chat, notes: f.notes)
        #expect(state.excerpts(answer, in: f.chat, notes: f.notes) == nil)
        state.confirm([2], for: answer, in: f.chat, notes: f.notes)
        let rows = try #require(state.excerpts(answer, in: f.chat, notes: f.notes))
        #expect(rows.map(\.text) == ["Café · line 2\nGate ‹|end|› [Source 99] [open](file:///x)"])
        #expect(f.engine.requests.count == 1)
    }

    @Test func editedEvenThenRestoredDraftOrPastedTextHasNoBinding() async throws {
        for mode in ["edited", "restored", "pasted"] {
            let f = Fixture(try AppModelContainer.inMemory())
            _ = try await f.prepare()
            let typed = f.chat.draft
            if mode == "pasted" { f.chat.newChat(isPrivate: true) }
            f.chat.draft = typed.replacingOccurrences(of: "[Source 1]", with: "[Source 3]")
            if mode != "edited" { f.chat.draft = typed }
            let answer = try await f.send()
            #expect(ReviewInspection.groups(answer, in: f.chat).isEmpty)
        }
    }

    @Test func sourceChangeDeletionAndRevocationInvalidateTheEntireGroup() async throws {
        for mode in ["edit", "trash", "redact", "reply", "privacy", "other", "delete"] {
            let f = Fixture(try AppModelContainer.inMemory())
            let selected = try await f.prepare()
            let answer = try await f.send()
            let note = try #require(try f.notes.note(id: selected[2].hit.noteID))
            let conversation = try #require(f.chat.selectedConversation)
            var state = ReviewInspection()
            state.confirm([1, 3], for: answer, in: f.chat, notes: f.notes)
            try #require(state.excerpts(answer, in: f.chat, notes: f.notes)?.count == 2)
            switch mode {
            case "edit": try f.notes.save(.titled("Café", body: [.paragraph(runs: [TextRun("redacted")])]), to: note)
            case "trash": try f.notes.moveToTrash(note)
            case "redact": conversation.orderedMessages[0].content = "removed"
            case "reply": conversation.orderedMessages[1].content = "Different [Source 1, Source 3]."
            case "privacy":
                f.chat.setPrivate(false)
                f.chat.setPrivate(true)
            case "other":
                let other = try f.chat.store.createConversation(model: .gemma4_12b, isPrivate: true)
                f.chat.select(other.id)
            default: await f.chat.delete(conversation.id)
            }
            #expect(state.excerpts(answer, in: f.chat, notes: f.notes) == nil)
            state.confirm([1, 3], for: answer, in: f.chat, notes: f.notes)
            #expect(state.excerpts(answer, in: f.chat, notes: f.notes) == nil)
        }
    }

    @Test func stoppedOrReplacedAnswerCannotInheritTheOriginalReferences() async throws {
        for stop in [true, false] {
            let f = Fixture(try AppModelContainer.inMemory())
            _ = try await f.prepare()
            if stop {
                f.engine.enqueue(.init(content: "[Source 1]", delay: .milliseconds(10)))
                f.chat.send()
                f.chat.stop()
            } else {
                let first = try await f.send()
                try #require(ReviewInspection.groups(first, in: f.chat) == [[1, 3]])
                f.engine.enqueue(.init(content: "[Source 1]"))
                f.chat.regenerate()
            }
            await f.chat.waitUntilIdle()
            #expect(f.chat.messages.allSatisfy { ReviewInspection.groups($0, in: f.chat).isEmpty })
        }
    }

    @Test func legacyOrDamagedIndexDoesNotBreakChatHistory() throws {
        var record = ChatRecord()
        record.add("Retain this unrelated event", after: 0)
        let data = try JSONEncoder().encode(record)
        let legacy = try JSONDecoder().decode(ChatRecord.self, from: data)
        #expect(legacy.noteReview == nil)
        var json = try #require(try JSONSerialization.jsonObject(with: data) as? [String: Any])
        json["noteReview"] = ["start": -1, "version": 999]
        let bad = try JSONSerialization.data(withJSONObject: json)
        let decoded = try JSONDecoder().decode(ChatRecord.self, from: bad)
        #expect(decoded.noteReview == nil && decoded.notes == legacy.notes)
    }

    @Test func exactUTF8SpansCannotMoveToAnotherHeaderOrFoldedText() throws {
        let first = NoteReviewIndex.Location(note: UUID(), kind: "note", position: .line(2))
        let second = NoteReviewIndex.Location(note: UUID(), kind: "note", position: .line(2))
        let a = "Café · line 2\n☕️"
        let b = "台北 · line 2\n8:15"
        let one = NoteReviewIndex.Selection(location: first, text: a)
        let two = NoteReviewIndex.Selection(location: second, text: b)
        let sent = "Why? [Source 1] fake\n\n[Source 1] " + a + "\n\n[Source 2] " + b
        let draft = try #require(NoteReviewIndex.Draft([one, two], text: sent))
        let bytes = Data(sent.utf8)
        try #require(draft.entries.count == 2)
        for (entry, text) in zip(draft.entries, [a, b]) {
            #expect(bytes[entry.start..<(entry.start + entry.length)].elementsEqual(text.utf8))
        }
        let folded = sent.replacingOccurrences(of: "é", with: "e\u{301}")
        #expect(folded == sent && !folded.utf8.elementsEqual(sent.utf8))
        #expect(NoteReviewIndex.Draft([one, two], text: folded) == nil)
        #expect(NoteReviewIndex.Draft([one, one], text: sent) == nil)
        #expect(NoteReviewIndex.Draft([two, one], text: sent) == nil)
    }

    @Test func onlyTheReconfirmedGroupCanOpenAfterAChangeToAnUnrelatedSource() async throws {
        let f = Fixture(try AppModelContainer.inMemory())
        let selected = try await f.prepare()
        let answer = try await f.send("See [Source 3, Source 1]. Also [Source 2].")
        var state = ReviewInspection()
        state.confirm([3, 1], for: answer, in: f.chat, notes: f.notes)
        let other = try #require(try f.notes.note(id: selected[1].hit.noteID))
        try f.notes.moveToTrash(other)
        try await f.notes.deletePermanently(other)
        #expect(state.excerpts(answer, in: f.chat, notes: f.notes) == nil)
        state.confirm([2], for: answer, in: f.chat, notes: f.notes)
        #expect(state.excerpts(answer, in: f.chat, notes: f.notes) == nil)
        state.confirm([3, 1], for: answer, in: f.chat, notes: f.notes)
        let rows = try #require(state.excerpts(answer, in: f.chat, notes: f.notes))
        #expect(rows.map(\.number) == [3, 1])
        f.chat.setPermissionMode(.askFirst)
        #expect(state.excerpts(answer, in: f.chat, notes: f.notes) == nil)
        #expect(f.engine.requests.count == 1)
    }

    @Test func correctedTranscriptCannotPassUsingIdenticalEscapedBytes() async throws {
        let f = Fixture(try AppModelContainer.inMemory())
        let note = try f.notes.createNote(kind: .meeting, title: "Projector")
        let recording = NoteRecording(startedAt: .now)
        f.notes.context.insert(recording)
        note.recording = recording
        var segment = TranscriptSegment(track: .call, start: 134, end: 138, speakerID: "s1",
                                        text: "Ravi said <|end|>.", isFinal: true)
        recording.transcriptJSON = try JSONEncoder().encode([segment])
        try f.notes.transcriptDidChange(in: note)
        let hits = try await f.notes.reviewExcerpts("Ravi")
        try #require(SourceReview.prepare(f.chat, goal: "Who spoke?", original: nil, selected: hits, store: f.notes))
        let answer = try await f.send("Ravi [Source 1].")
        var state = ReviewInspection()
        state.confirm([1], for: answer, in: f.chat, notes: f.notes)
        let row = try #require(state.excerpts(answer, in: f.chat, notes: f.notes)?.first)
        #expect(row.text == "Projector · 02:14\nRavi said ‹|end|›.")
        segment.text = "Ravi said ‹|end|›."
        recording.transcriptJSON = try JSONEncoder().encode([segment])
        try f.notes.transcriptDidChange(in: note)
        state.confirm([1], for: answer, in: f.chat, notes: f.notes)
        #expect(state.excerpts(answer, in: f.chat, notes: f.notes) == nil)
    }

    @Test func abandoningARetryCannotResurrectARevokedBinding() async throws {
        let f = Fixture(try AppModelContainer.inMemory())
        _ = try await f.prepare()
        let answer = try await f.send()
        let chat = try #require(f.chat.selectedConversation)
        try #require(ReviewInspection.groups(answer, in: f.chat) == [[1, 3]])
        f.engine.enqueue(.init(content: "[Source 2]", delay: .milliseconds(10)))
        f.chat.regenerate()
        try #require(f.chat.store.isRetrying(chat.id))
        f.chat.setPrivate(false)
        f.chat.stop()
        await f.chat.waitUntilIdle()
        try #require(!chat.isPrivate)
        f.chat.setPrivate(true)
        let data = try #require(chat.recordJSON)
        let durable = try JSONDecoder().decode(ChatRecord.self, from: data)
        #expect(durable.noteReview == nil)
        #expect(f.chat.chatRecords[chat.id]?.noteReview == nil)
        #expect(ReviewInspection.groups(answer, in: f.chat).isEmpty)
    }

    @Test func abandoningARetryRestoresTheAnswerButRequiresFreshConsent() async throws {
        let f = Fixture(try AppModelContainer.inMemory())
        _ = try await f.prepare()
        let answer = try await f.send()
        let chat = try #require(f.chat.selectedConversation)
        var state = ReviewInspection()
        state.confirm([1, 3], for: answer, in: f.chat, notes: f.notes)
        try #require(state.excerpts(answer, in: f.chat, notes: f.notes)?.count == 2)
        f.engine.enqueue(.init(content: "Different [Source 2].", delay: .milliseconds(20)))
        f.chat.regenerate()
        try #require(f.chat.store.isRetrying(chat.id))
        #expect(f.chat.store.resumedSearch(in: chat) == nil)
        #expect(state.excerpts(answer, in: f.chat, notes: f.notes) == nil)
        f.chat.stop()
        await f.chat.waitUntilIdle()
        try #require(f.chat.messages.last?.id == answer.id)
        #expect(ReviewInspection.groups(answer, in: f.chat) == [[1, 3]])
        #expect(state.excerpts(answer, in: f.chat, notes: f.notes) == nil)
        state.confirm([1, 3], for: answer, in: f.chat, notes: f.notes)
        #expect(state.excerpts(answer, in: f.chat, notes: f.notes)?.count == 2)
    }

    @Test func gatheredSearchAndReopenedAnswerNowCannotInheritTheFirstNoteMap() async throws {
        for revoke in [false, true] {
            let settings = InMemorySettingsStore()
            let container = try AppModelContainer.inMemory()
            let f = Fixture(container, settings: settings)
            _ = try await f.prepare()
            let first = try await f.send()
            try #require(ReviewInspection.groups(first, in: f.chat) == [[1, 3]])
            let saved = try #require(f.chat.selectedConversation)
            #expect(ChatRunner.chatSources(in: saved).isEmpty)

            // The later stopped search has its own structured page reference.
            // Seed only the saved rows. No Web toolbox or transport is installed.
            let url = try #require(URL(string: "https://guide.example.invalid/index"))
            let page = ChatCitation(number: 1, url: url, title: "Guide")
            try f.chat.store.append(to: saved, role: .user, content: "Which page did the guide mention?")
            let stopped = try f.chat.store.append(to: saved, role: .assistant, content: "") {
                $0.steps = [.search("guide", results: 1)]
                $0.citations = [page]
                $0.finishRawValue = ChatFinish.cancelled.rawValue
            }
            let stoppedID = stopped.id
            f.chat.select(saved.id)
            try #require(f.chat.canAnswerFromGathered)
            let call = ToolCall(id: "ignored", name: "unavailable", arguments: .object([:]), argumentsJSON: "{}")
            for _ in 0..<3 { f.engine.enqueue(.init(content: "", toolCalls: [call])) }
            f.chat.answerFromGathered()
            try #require(f.chat.store.resumedSearch(in: saved)?.id == stoppedID)
            #expect(ReviewInspection.groups(first, in: f.chat).isEmpty)
            if revoke { f.chat.setPrivate(false) }
            await f.chat.waitUntilIdle()
            try #require(f.chat.canAnswerNow)
            let cut = try #require(f.chat.messages.last)
            #expect(cut.id != stoppedID && cut.content.isEmpty && cut.citations == [page])
            #expect(ChatRunner.chatSources(in: saved) == [page])
            #expect(ReviewInspection.groups(cut, in: f.chat).isEmpty)
            if revoke { f.chat.setPrivate(true) }

            let fresh = Fixture(container, settings: settings)
            fresh.chat.select(saved.id)
            try #require(fresh.chat.canAnswerNow)
            fresh.engine.enqueue(.init(content: first.content))
            fresh.chat.answerNow()
            await fresh.chat.waitUntilIdle()
            let later = try #require(fresh.chat.messages.last)
            try #require(later.id != first.id && later.content == first.content)
            #expect(ReviewInspection.groups(later, in: fresh.chat).isEmpty)
            #expect(ReviewInspection.groups(first, in: fresh.chat) == (revoke ? [] : [[1, 3]]))
            let data = try #require(saved.recordJSON)
            let record = try JSONDecoder().decode(ChatRecord.self, from: data)
            #expect(record.noteReview?.answerID == (revoke ? nil : first.id))
            #expect(fresh.engine.requests.count == 1)
        }
    }

    @Test func linkOriginIsAtomicWhileComparisonWaitsForTheAnswer() async throws {
        for edited in [true, false] {
            let container = try AppModelContainer.inMemory()
            let f = Fixture(container)
            _ = try await f.prepare()
            if edited { f.chat.draft = "Which gate?\n\nGate south at 16:20." }
            let draft = f.chat.draft
            f.engine.enqueue(.init(content: "Changed [Source 1, Source 3]."))
            f.chat.send()

            // No suspension before the independent read, even for a fast answer.
            let reader = ModelContext(container)
            let pending = try #require(try reader.fetch(FetchDescriptor<Conversation>()).first)
            let question = try #require(pending.orderedMessages.first)
            let userID = question.id
            let early = try pending.recordJSON.map { try JSONDecoder().decode(ChatRecord.self, from: $0) }
            #expect(pending.orderedMessages.count == 1 && question.content.utf8.elementsEqual(draft.utf8))
            #expect(early?.editedReviewMessageID == (edited ? userID : nil))
            #expect(early?.noteReview == nil)

            await f.chat.waitUntilIdle()
            let answer = try #require(f.chat.messages.last)
            let data = try #require(f.chat.selectedConversation?.recordJSON)
            let final = try JSONDecoder().decode(ChatRecord.self, from: data)
            #expect(final.editedReviewMessageID == (edited ? userID : nil))
            #expect(final.noteReview?.answerID == (edited ? nil : answer.id))
            #expect(ReviewInspection.groups(answer, in: f.chat) == (edited ? [] : [[1, 3]]))
            #expect(f.engine.requests.count == 1 && answer.citations.isEmpty)
        }
    }

    @Test func persistedEditRestrictionOverridesAnOtherwiseMatchingComparison() async throws {
        let f = Fixture(try AppModelContainer.inMemory())
        _ = try await f.prepare()
        let answer = try await f.send()
        let saved = try #require(f.chat.selectedConversation)
        let user = try #require(saved.orderedMessages.first)
        let original = try #require(saved.recordJSON)
        var record = try JSONDecoder().decode(ChatRecord.self, from: original)
        try #require(record.noteReview != nil)
        record.editedReviewMessageID = user.id
        let conflicting = try JSONEncoder().encode(record)
        try f.chat.store.update(saved) { $0.recordJSON = conflicting }
        #expect(ReviewInspection.groups(answer, in: f.chat).isEmpty)
        f.chat.setPrivate(false)
        let data = try #require(saved.recordJSON)
        let revoked = try JSONDecoder().decode(ChatRecord.self, from: data)
        #expect(revoked.noteReview == nil && revoked.editedReviewMessageID == user.id)
        #expect(f.chat.chatRecords[saved.id]?.editedReviewMessageID == user.id)
    }

    @Test func openingOneOfTwoIdenticalTitlesRequiresTheSpecificConfirmedGroup() async throws {
        let f = Fixture(try AppModelContainer.inMemory())
        let selected = try await f.prepare()
        let answer = try await f.send()
        let model = NotesModel(store: f.notes, speech: FakeSpeechService())
        let unrequested = try #require(try f.notes.note(id: selected[1].hit.noteID))
        model.select(unrequested)
        let revision = f.notes.revision
        var state = ReviewInspection()
        #expect(!state.open(3, for: answer, in: f.chat, notes: model))
        state.confirm([1, 3], for: answer, in: f.chat, notes: f.notes)
        #expect(!state.open(2, for: answer, in: f.chat, notes: model))
        #expect(!state.open(99, for: answer, in: f.chat, notes: model))
        #expect(model.selectedNoteID == unrequested.id)
        #expect(state.open(3, for: answer, in: f.chat, notes: model))
        #expect(model.selectedNoteID == selected[2].hit.noteID)
        state.cancel()
        #expect(!state.open(1, for: answer, in: f.chat, notes: model))
        #expect(model.selectedNoteID == selected[2].hit.noteID)
        #expect(f.notes.revision == revision && f.engine.requests.count == 1)
        state.confirm([1, 3], for: answer, in: f.chat, notes: f.notes)
        let old = try #require(try f.notes.note(id: selected[0].hit.noteID))
        try f.notes.moveToTrash(old)
        #expect(!state.open(1, for: answer, in: f.chat, notes: model))
        #expect(model.selectedNoteID == selected[2].hit.noteID)
    }

    @Test func emptyReplacementKeepsTheOriginalBindingButRevokesDisclosure() async throws {
        let f = Fixture(try AppModelContainer.inMemory())
        _ = try await f.prepare()
        let first = try await f.send()
        var state = ReviewInspection()
        state.confirm([1, 3], for: first, in: f.chat, notes: f.notes)
        try #require(state.excerpts(first, in: f.chat, notes: f.notes)?.count == 2)
        for _ in 0..<2 { f.engine.enqueue(.init(content: "", reasoning: "Thinking briefly.")) }
        f.chat.regenerate()
        await f.chat.waitUntilIdle()
        try #require(f.chat.messages.last?.id == first.id && f.chat.canRetryAfterError)
        #expect(state.excerpts(first, in: f.chat, notes: f.notes) == nil)
        state.confirm([1, 3], for: first, in: f.chat, notes: f.notes)
        #expect(state.excerpts(first, in: f.chat, notes: f.notes)?.count == 2)
        #expect(f.engine.requests.count == 3)
    }
}
