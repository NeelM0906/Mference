import Foundation
@testable import MferenceAppCore
@testable import MferenceAppUI
import SwiftData
import Testing

private struct ReviewReadProbe: ToolPlugin, ToolSession {
    let id = "review-probe"
    let title = "Local desk"
    let symbol = "tray"
    let tools = [ToolSpec(definition: ToolDefinition(name: "read_desk", description: "Check the desk.",
                                                    parameters: .object(["type": .string("object"),
                                                                         "properties": .object([:])])),
                          effect: .reads, title: "Check the desk", defaultSetting: .allow)]
    @MainActor func makeSession(_ context: ToolSessionContext) -> (any ToolSession)? { self }
    func systemPrompt(now: Date) -> String? { "DESK-PLUGIN-718" }
    func run(_ call: ToolCall, context: ToolRunContext) async -> ToolOutcome {
        Issue.record("No call was scripted")
        return ToolOutcome(content: "")
    }
}

@MainActor
@Suite struct ExcerptOnlyReviewTests {
    @MainActor private final class Fixture {
        let notes: NoteStore
        let chat: ChatViewModel
        let engine = ScriptedEngineService(fallback: .init(content: "The hall [Source 1]."))

        init(_ container: ModelContainer, _ settings: InMemorySettingsStore) {
            notes = NoteStore(container: container, attachments: .temporary(), speech: FakeSpeechService())
            chat = ChatViewModel(service: engine, store: ConversationStore(container: container),
                                 toolSettings: ToolSettings(store: settings), plugins: [ReviewReadProbe()])
        }

        func prepare(goal: String = "Which door?") async throws -> String {
            try notes.createNote(title: "Hall", body: [.paragraph(runs: [TextRun("Use the side entrance.")])])
            let rows = try await notes.reviewExcerpts("entrance")
            try #require(rows.count == 1)
            try #require(SourceReview.prepare(chat, goal: goal, original: nil, selected: rows, store: notes))
            try #require(chat.permissionMode == .readOnly && !chat.webEnabled && !chat.filesEnabled && chat.isPrivate)
            return chat.draft
        }

        func check(_ expected: String, restricted: Bool) throws {
            try #require(chat.errorMessage == nil && chat.toolApprovals.pending.isEmpty)
            let request = try #require(engine.requests.last)
            let header = try #require(request.turns.first?.content)
            let sent = try #require(request.turns.last { $0.role == .user }?.content)
            try #require(sent.utf8.elementsEqual(expected.utf8))
            let facts = header.contains("DESK-MEMORY-417")
            let instructions = header.contains("DESK-PLUGIN-718")
            let read = request.options.tools.contains { $0.name == "read_desk" }
            if restricted {
                #expect(!facts)
                #expect(!instructions)
                #expect(request.options.tools.isEmpty)
            } else {
                #expect(facts && instructions && read)
            }
            #expect(chat.permissionMode == .readOnly)
        }
    }

    @Test(arguments: [false, true])
    func reviewEstimateMatchesTheFirstRequestAndItsRetry(_ dated: Bool) async throws {
        let container = try AppModelContainer.inMemory()
        _ = try MemoryStore(container: container).add("DESK-MEMORY-417")
        let f = Fixture(container, InMemorySettingsStore())
        let day = Date(timeIntervalSince1970: 1_800_000_000)
        f.chat.now = { day }
        let draft = try await f.prepare(goal: dated ? "Which door is open today?" : "Which door?")
        let expected = draft + (dated ? "\n\n" + ChatSystemPrompt.dateNote(now: day) : "")
        let before = try #require(f.chat.contextUsage)
        let ring = try #require(LiveChatMapping.metrics(stats: f.chat.chatStats, context: before).context)
        try #require(before.isEstimate && ring.isEstimate && f.engine.requests.isEmpty)
        #expect(try f.chat.store.conversations().isEmpty)
        #expect(f.chat.chatRecords.records.isEmpty && f.chat.selectedID == nil)

        f.chat.send()
        let atSend = f.chat.contextUsage
        await f.chat.waitUntilIdle()
        try #require(f.engine.requests.count == 1)
        try f.check(expected, restricted: true)
        let request = f.engine.requests[0]
        let header = try #require(request.turns.first?.content)
        var reported = try #require(f.chat.contextUsage)
        try #require(reported.measuredPrompt != nil)
        // The fake's prepared-token total is intentionally arbitrary. Keep
        // the runner's real component estimates from these exact turns.
        reported.measuredPrompt = nil
        try #require(reported.instructions == ContextBudget.tokens(characters: header.count))
        try #require(reported.conversation == ContextBudget.tokens(characters: expected.count))
        try #require(reported.tools == 0 && reported.summary == 0)
        #expect(before == reported)
        #expect(atSend == reported)
        #expect(ring.used == reported.total)

        let id = try #require(f.chat.selectedID)
        f.chat.newChat(isPrivate: true)
        f.chat.select(id)
        try #require((f.chat.contextUsage?.tools ?? 0) > 0) // next ordinary turn
        f.chat.regenerate()
        let atRetry = f.chat.contextUsage
        await f.chat.waitUntilIdle()
        try #require(f.engine.requests.count == 2)
        try f.check(expected, restricted: true)
        #expect(atRetry == reported)

        f.chat.setWebEnabled(true)
        try #require(f.chat.webEnabled && (f.chat.contextUsage?.tools ?? 0) > 0)
        f.chat.regenerate()
        await f.chat.waitUntilIdle()
        try #require(f.engine.requests.count == 3)
        try f.check(expected, restricted: false)
    }

    @Test(arguments: [false, true])
    func switchingPrivacyAfterPressureBeforeTextRefreshesTheReviewEstimate(_ restorePrivate: Bool) async throws {
        let container = try AppModelContainer.inMemory()
        _ = try MemoryStore(container: container).add("DESK-MEMORY-417")
        let f = Fixture(container, InMemorySettingsStore())
        let day = Date(timeIntervalSince1970: 1_800_000_000)
        f.chat.now = { day }
        let draft = try await f.prepare(goal: "Which door is open today?")
        let clock = ChatSystemPrompt.dateNote(now: day)
        let sent = draft + "\n\n" + clock
        let revision = f.notes.revision
        f.engine.enqueue(.init(content: "", error: .pressureInterruption))
        f.chat.send()
        await f.chat.waitUntilIdle()
        let chat = try #require(f.chat.selectedConversation)
        try #require(f.engine.requests.count == 1 && chat.orderedMessages.count == 1)
        try #require(f.chat.errorMessage == EngineServiceError.pressureInterruption.userMessage)
        try #require(f.chat.canRetryAfterError && f.chat.isPrivate)
        let original = f.engine.requests[0]
        try #require(original.options.tools.isEmpty && original.turns.last?.content == sent)
        try #require(f.chat.chatRecords[chat.id]?.excerptQuestion != nil)
        try #require(f.chat.chatRecords[chat.id]?.noteReview == nil)
        let held = try #require(f.chat.contextUsage)
        try #require(held.tools == 0 && held.measuredPrompt != nil)

        // The person's explicit mode change affects the pending retry. It
        // cannot regenerate, re-date the question or grant a comparison.
        f.chat.now = { day.addingTimeInterval(172_800) }
        f.chat.setPrivate(false)
        let regular = try #require(f.chat.contextUsage)
        #expect(regular.isEstimate && regular.tools > 0 && regular.instructions > held.instructions)
        if restorePrivate { f.chat.setPrivate(true) }
        let before = try #require(f.chat.contextUsage)
        try #require(f.engine.requests.count == 1 && chat.isPrivate == restorePrivate)
        f.chat.regenerate()
        let atRetry = f.chat.contextUsage
        await f.chat.waitUntilIdle()
        try #require(f.engine.requests.count == 2 && chat.orderedMessages.count == 2)
        try f.check(sent, restricted: restorePrivate)
        let answer = try #require(f.chat.messages.last)
        #expect(answer.finish == .stop && ReviewInspection.groups(answer, in: f.chat).isEmpty)
        #expect(f.chat.chatRecords[chat.id]?.noteReview == nil && f.notes.revision == revision)
        #expect(f.chat.chatRecords[chat.id]?.notes[0] == [clock])
        var actual = try #require(f.chat.contextUsage)
        try #require(actual.measuredPrompt != nil)
        actual.measuredPrompt = nil
        #expect(before == actual)
        #expect(atRetry == actual)
    }

    @Test func reviewEstimateFollowsEligibilityWithoutChangingDraftOrControls() async throws {
        let container = try AppModelContainer.inMemory()
        _ = try MemoryStore(container: container).add("DESK-MEMORY-417")
        let f = Fixture(container, InMemorySettingsStore())
        let draft = try await f.prepare()
        let prepared = try #require(f.chat.contextUsage)
        #expect(prepared.tools == 0 && prepared.conversation > 0)
        f.chat.attach([URL(filePath: "/synthetic/unsupported.key")])
        let chip = try #require(f.chat.pendingAttachments.first)
        #expect(!f.chat.canSend && (f.chat.contextUsage?.tools ?? 0) > 0)
        f.chat.removeAttachment(chip.id)
        #expect(f.chat.contextUsage == prepared && f.chat.draft == draft)
        f.chat.setPermissionMode(.askFirst)
        #expect((f.chat.contextUsage?.tools ?? 0) > 0)
        f.chat.setPermissionMode(.readOnly)
        #expect(f.chat.contextUsage == prepared)
        f.chat.draft += " "
        let edited = try #require(f.chat.contextUsage)
        #expect(edited.tools > 0 && edited.instructions > prepared.instructions && edited.conversation == 0)
        f.chat.draft = draft
        #expect(f.chat.contextUsage == edited && f.engine.requests.isEmpty)
        f.chat.send()
        await f.chat.waitUntilIdle()
        try #require(f.engine.requests.count == 1)
        try f.check(draft, restricted: false)
    }

    @Test func selectedReviewExcludesMemoryAndToolsButIdenticalTypedTextDoesNot() async throws {
        let container = try AppModelContainer.inMemory()
        _ = try MemoryStore(container: container).add("DESK-MEMORY-417")
        let f = Fixture(container, InMemorySettingsStore())
        let text = try await f.prepare()
        let revision = f.notes.revision
        f.chat.send()
        await f.chat.waitUntilIdle()
        try #require(f.engine.requests.count == 1)
        try f.check(text, restricted: true)
        let reply = try #require(f.chat.messages.last)
        #expect(ReviewInspection.groups(reply, in: f.chat) == [[1]])
        f.chat.newChat(isPrivate: true)
        f.chat.setPermissionMode(.readOnly)
        f.chat.draft = text
        f.chat.send()
        await f.chat.waitUntilIdle()
        try #require(f.engine.requests.count == 2)
        try f.check(text, restricted: false)
        let copy = try #require(f.chat.messages.last)
        #expect(ReviewInspection.groups(copy, in: f.chat).isEmpty)
        #expect(f.notes.revision == revision && f.chat.toolApprovals.grants.isEmpty)
    }

    @Test func aSavedReviewRetryUsesOnlyItsOriginalQuestionThenReleasesTheNextTurn() async throws {
        let root = FileManager.default.temporaryDirectory.appending(path: UUID().uuidString)
        defer { try? FileManager.default.removeItem(at: root) }
        let url = root.appending(path: "review.store")
        let settings = InMemorySettingsStore()
        let id: UUID, draft: String
        do {
            let container = try AppModelContainer.make(at: url)
            _ = try MemoryStore(container: container).add("DESK-MEMORY-417")
            let f = Fixture(container, settings)
            draft = try await f.prepare()
            f.chat.send()
            // Read the committed first row from another context before
            // yielding to the generation task. No answer is needed to retry.
            let reader = ModelContext(container)
            let saved = try #require(try reader.fetch(FetchDescriptor<Conversation>()).first)
            id = saved.id
            let user = try #require(saved.orderedMessages.first)
            let data = try #require(saved.recordJSON)
            let record = try JSONDecoder().decode(ChatRecord.self, from: data)
            let scope = try #require(record.excerptQuestion)
            #expect(saved.orderedMessages.count == 1 && scope.chat == id && scope.user == user.id)
            #expect(scope.digest == NoteReviewIndex.Draft.hash(draft) && record.noteReview == nil)
            await f.chat.waitUntilIdle()
            try f.check(draft, restricted: true)
            let hits = try await f.notes.reviewExcerpts("entrance")
            let hit = try #require(hits.first)
            let note = try #require(try f.notes.note(id: hit.hit.noteID))
            try f.notes.save(.titled("Hall", body: [.paragraph(runs: [TextRun("Use the other door.")])]), to: note)
        }
        let reopened = Fixture(try AppModelContainer.make(at: url), settings)
        reopened.chat.select(id)
        try #require(reopened.engine.requests.isEmpty)
        reopened.chat.regenerate()
        await reopened.chat.waitUntilIdle()
        try #require(reopened.engine.requests.count == 1)
        try reopened.check(draft, restricted: true)
        let retry = try #require(reopened.chat.messages.last)
        #expect(ReviewInspection.groups(retry, in: reopened.chat).isEmpty)

        // The same question sent deliberately as a new turn is ordinary.
        reopened.chat.draft = draft
        reopened.chat.send()
        await reopened.chat.waitUntilIdle()
        try #require(reopened.engine.requests.count == 2)
        try reopened.check(draft, restricted: false)
    }

    @Test func turningWebOnBeforeRetryRestoresNormalEligibilityWithoutAWebProvider() async throws {
        let container = try AppModelContainer.inMemory()
        _ = try MemoryStore(container: container).add("DESK-MEMORY-417")
        let f = Fixture(container, InMemorySettingsStore())
        let draft = try await f.prepare()
        f.chat.send()
        await f.chat.waitUntilIdle()
        try f.check(draft, restricted: true)
        f.chat.setWebEnabled(true)
        try #require(f.chat.webEnabled)
        f.chat.regenerate()
        await f.chat.waitUntilIdle()
        try #require(f.engine.requests.count == 2)
        try f.check(draft, restricted: false)
    }

    @Test(arguments: ["edit", "restore", "stale"])
    func editsDoNotCreateScopeOrBypassSourceValidation(_ mode: String) async throws {
        let container = try AppModelContainer.inMemory()
        _ = try MemoryStore(container: container).add("DESK-MEMORY-417")
        let f = Fixture(container, InMemorySettingsStore())
        let original = try await f.prepare()
        f.chat.draft += "\nPlease give the reason."
        if mode == "restore" { f.chat.draft = original }
        if mode == "stale" {
            let hits = try await f.notes.reviewExcerpts("entrance")
            let hit = try #require(hits.first)
            let note = try #require(try f.notes.note(id: hit.hit.noteID))
            try f.notes.moveToTrash(note)
        }
        let draft = f.chat.draft
        f.chat.send()
        await f.chat.waitUntilIdle()
        if mode == "stale" {
            #expect(f.engine.requests.isEmpty && f.chat.errorMessage != nil && f.chat.selectedID == nil)
            #expect(f.chat.draft == draft)
        } else {
            try #require(f.engine.requests.count == 1)
            try f.check(draft, restricted: false)
            let id = try #require(f.chat.selectedID)
            #expect(f.chat.chatRecords[id]?.excerptQuestion == nil)
        }
    }
}
