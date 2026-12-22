import Foundation
@testable import MferenceAppCore
import SwiftData
import Synchronization
import Testing

/// A prompt that only grows (spec 3.1, 8): scripted chats on the fake engine
/// where every request repeats the one before and only adds to it, unless
/// the chat's record logs why not (a rewrite, a rewind, new sections).
@MainActor
@Suite struct ChatRecordTests {
    static let day1 = Date(timeIntervalSince1970: 1_800_000_000)
    static let day2 = day1.addingTimeInterval(86_400)

    static func search(_ id: String) -> ToolCall {
        ToolCall(id: id, name: "web_search", arguments: .object(["query": .string(id)]),
                 argumentsJSON: "{\"query\":\"\(id)\"}")
    }

    static func ask(_ chat: ChatViewModel, _ text: String) async {
        chat.draft = text
        chat.send()
        await chat.waitUntilIdle()
    }

    /// Every pair of requests with nothing logged between them: the later
    /// one extends the earlier one. Returns how many pairs were checked.
    @discardableResult
    static func expectEachRequestExtendsTheLast(_ service: ScriptedEngineService, _ record: ChatRecord,
                                                sourceLocation: SourceLocation = #_sourceLocation) -> Int {
        let requests = service.requests
        #expect(record.requestCount == requests.count, sourceLocation: sourceLocation)
        var checked = 0
        var explained = false
        var previous: Int?
        for event in record.events {
            switch event {
            case .request(let number):
                if let previous, !explained, number - 1 < requests.count {
                    let before = requests[previous - 1]
                    let after = requests[number - 1]
                    #expect(ChatRecord.extends(after.turns, before.turns), "request \(number)",
                            sourceLocation: sourceLocation)
                    #expect(after.options.tools == before.options.tools, sourceLocation: sourceLocation)
                    checked += 1
                }
                previous = number
                explained = false
            case .rewrite, .rewind, .sections, .summary:
                explained = true
            case .note, .aside:
                break
            }
        }
        return checked
    }

    // MARK: A long tool chat

    @Test func aToolChatOnlyEverGrowsItsPrompt() async throws {
        let service = ScriptedEngineService(replies: [
            .init(content: "", reasoning: "Search.", toolCalls: [Self.search("a")]),
            .init(content: "The Duo is $499 [1]."),
            .init(content: "Glad to help."),
            .init(content: "", toolCalls: [Self.search("b")]),
            .init(content: "", toolCalls: [Self.search("c")]),
            .init(content: "Both say $499 [1]."),
            .init(content: "You're welcome."),
        ])
        let (chat, _) = try ChatViewModelTests.viewModel(service, tools: StubToolbox())
        chat.now = { Self.day1 }
        chat.setWebEnabled(true)
        for question in ["Best desk deal?", "Thanks", "Check it again twice", "Thanks again"] {
            await Self.ask(chat, question)
        }
        #expect(chat.errorMessage == nil)
        let id = try #require(chat.selectedID)
        let record = try #require(chat.chatRecords[id])

        try #require(service.requests.count == 7)
        #expect(record.rewrites.isEmpty)
        #expect(Self.expectEachRequestExtendsTheLast(service, record) == 6)
        // The system turn is the same throughout, and carries no date.
        let system = service.requests[0].turns[0]
        #expect(service.requests.allSatisfy { $0.turns[0] == system })
        #expect(system.content?.contains("Today is") == false)
        // The date is a note in the first question.
        #expect(service.requests[0].turns[1].content
                == "Best desk deal?\n\n" + ChatSystemPrompt.dateNote(now: Self.day1))
        // Earlier answers keep their tool rounds and source numbers.
        let last = try #require(service.requests.last)
        #expect(last.turns.filter { $0.role == .tool }.count == 3)
        #expect(last.turns.contains { $0.role == .assistant && $0.content == "The Duo is $499 [1]." })
    }

    // MARK: Notes

    @Test func aNewDayAddsANoteAndMemoryRebuildsTheSystemTurn() async throws {
        let service = ScriptedEngineService(replies: [.init(content: "Hi."), .init(content: "Noted.")])
        let container = try AppModelContainer.inMemory()
        let memory = MemoryStore(container: container)
        _ = try memory.add("I live in Lisbon.")
        let chat = ChatViewModel(service: service, store: ConversationStore(container: container))
        chat.now = { Self.day1 }
        await Self.ask(chat, "Hello")
        chat.now = { Self.day2 }
        _ = try memory.add("I am vegetarian.")
        await Self.ask(chat, "Dinner ideas?")

        let id = try #require(chat.selectedID)
        let record = try #require(chat.chatRecords[id])
        #expect(record.rewrites == [ChatRecord.memoryChanged])
        #expect(Self.expectEachRequestExtendsTheLast(service, record) == 0)
        let first = service.requests[0].turns
        let second = service.requests[1].turns
        #expect(first[0].content?.contains("- I live in Lisbon.") == true)
        #expect(first[0].content?.contains("vegetarian") == false)
        #expect(second[0].content?.contains("- I live in Lisbon.") == true)
        #expect(second[0].content?.contains("- I am vegetarian.") == true)
        let question = try #require(second.last?.content)
        #expect(question == "Dinner ideas?\n\n" + ChatSystemPrompt.dateNote(now: Self.day2))
    }

    @Test func editDisableAndDeleteRemoveMemoryFromHiddenHistory() async throws {
        let service = ScriptedEngineService(replies: [], fallback: .init(content: "Okay."))
        let container = try AppModelContainer.inMemory()
        let memory = MemoryStore(container: container)
        let item = try #require(try memory.add("MEMORY-OLD-919"))
        let other = try #require(try memory.add("KEEP-225"))
        let store = ConversationStore(container: container)
        let chat = ChatViewModel(service: service, store: store)
        await Self.ask(chat, "Leave my message alone")
        let id = try #require(chat.selectedID)
        let conversation = try #require(try store.conversation(id: id))
        let data = try #require(conversation.recordJSON)
        #expect(!String(decoding: data, as: UTF8.self).contains("MEMORY-OLD-919"))
        #expect(service.requests.last?.turns.first?.content?.contains("MEMORY-OLD-919") == true)

        // Force a summary and its log entry to contain the old fact, as an
        // automatic compaction can. Neither copy may survive an edit.
        chat.chatRecords.update(id) { $0.summarize("Derived MEMORY-OLD-919", through: 1) }
        chat.chatRecords.save(conversation, in: store)
        try memory.edit(item, text: "MEMORY-NEW-817")
        #expect(chat.chatRecords[id]?.summary == nil)
        #expect(chat.chatRecords[id]?.lastRequest == nil)
        #expect(chat.chatRecords[id]?.sections.contains { $0.text.contains("MEMORY-NEW-817") } == true)
        let afterEdit = try #require(try ModelContext(container).fetch(FetchDescriptor<Conversation>()).first?.recordJSON)
        #expect(!String(decoding: afterEdit, as: UTF8.self).contains("MEMORY-OLD-919"))
        await Self.ask(chat, "Show current preferences")
        let after = try #require(service.requests.last?.turns)
        #expect(after.first?.content?.contains("MEMORY-NEW-817") == true)
        #expect(!after.contains { $0.content?.contains("MEMORY-OLD-919") == true })

        try memory.setEnabled(item, false)
        await Self.ask(chat, "Again")
        let disabled = try #require(service.requests.last?.turns)
        #expect(!disabled.contains { $0.content?.contains("MEMORY-NEW-817") == true })
        #expect(disabled.first?.content?.contains(other.text) == true)
        try memory.setEnabled(item, true)
        await Self.ask(chat, "Enabled again")
        #expect(service.requests.last?.turns.first?.content?.contains(item.text) == true)
        try memory.delete(item)
        try memory.deleteAll()
        let reopened = ChatViewModel(service: service, store: ConversationStore(container: container))
        reopened.select(id)
        await Self.ask(reopened, "After reopening")
        let latest = try #require(service.requests.last?.turns)
        #expect(!latest.contains { $0.content?.contains("MEMORY-") == true || $0.content?.contains("KEEP-225") == true })
        #expect(latest.contains { $0.role == .user && $0.content?.hasPrefix("Leave my message alone") == true })
    }

    @Test func migrationCleansLegacyNotesEventsAndSummariesInUnopenedChats() throws {
        let container = try AppModelContainer.inMemory()
        let store = ConversationStore(container: container)
        let conversation = try store.createConversation(model: .gemma4_12b)
        try store.append(to: conversation, role: .user, content: "The user wrote ORIGINAL-911")
        let old = """
        {"events":[{"sections":{"_0":[{"kind":"memory","text":"ORIGINAL-911"}]}},
         {"note":{"_0":"(What the person asks you to remember has changed. It is now: CORRECTION-912)","after":0}},
         {"summary":{"_0":"Inferred PARAPHRASE-913","through":0}}],
         "sections":[{"kind":"base","text":"Base"},{"kind":"memory","text":"ORIGINAL-911"},
         {"kind":"context","text":"Calendar context"}],
         "notes":{"0":["(What the person asks you to remember has changed. It is now: CORRECTION-912)",
         "(The person no longer asks you to remember anything about them.)","Keep this tool note"]},
         "knownMemory":"CORRECTION-912","requestCount":3,"thinking":true,
         "summary":{"text":"Inferred PARAPHRASE-913","through":0}}
        """
        try store.update(conversation) { $0.recordJSON = Data(old.utf8) }
        let memory = MemoryStore(container: container)
        try memory.migrateChatRecords()
        let migrated = try #require(conversation.recordJSON)
        let text = String(decoding: migrated, as: UTF8.self)
        #expect(!text.contains("ORIGINAL-911") && !text.contains("CORRECTION-912") && !text.contains("PARAPHRASE-913"))
        let restored = try #require(ChatRecord.restored(from: migrated, lastIndex: 0))
        #expect(restored.sections.map(\.text) == ["Base", "Calendar context"])
        #expect(restored.summary == nil && restored.thinking == true && restored.requestCount == 3)
        #expect(restored.notes[0] == ["Keep this tool note"])
        #expect(conversation.orderedMessages.first?.content == "The user wrote ORIGINAL-911")
        try memory.migrateChatRecords()
        #expect(conversation.recordJSON == migrated)
    }

    @Test func forgettingASourceCleansOtherChatsWhenPrivateOrDeleted() throws {
        for makePrivate in [true, false] {
            let container = try AppModelContainer.inMemory()
            let memory = MemoryStore(container: container)
            let store = ConversationStore(container: container)
            let source = try store.createConversation(model: .gemma4_12b)
            let other = try store.createConversation(model: .gemma4_12b)
            try memory.learn("Known via source", from: .chat(id: source.id))
            var record = ChatRecord()
            record.prepare(base: "Base", tools: nil, memory: ChatMemoryPrompt.text(facts: store.rememberedFacts()),
                           context: [], date: "Today", anchor: 0)
            record.summarize("Derived fact", through: 1)
            try store.update(other) { $0.recordJSON = record.saved }
            if makePrivate { try store.update(source) { $0.isPrivate = true } }
            else { try store.delete(source) }
            #expect(try memory.items().isEmpty)
            let data = try #require(other.recordJSON)
            #expect(!String(decoding: data, as: UTF8.self).contains("Derived fact"))
        }
    }

    @Test func deletingMemoryStopsAnInFlightSummary() async throws {
        let service = ScriptedEngineService(
            options: [ModelOption(model: .gemma4_12b, availability: .ready, contextLength: 0)],
            fallback: .init(content: String(repeating: "e", count: 2_000)),
            chooser: { turns, _ in
                ChatBudgetTests.isSummaryRequest(turns)
                    ? .init(content: ChatBudgetTests.summaryText + " SUMMARY-421", chunk: 0, delay: .seconds(1)) : nil
            })
        let (chat, container) = try await ChatBudgetTests.chat(service)
        let memory = MemoryStore(container: container)
        let item = try #require(try memory.add("SUMMARY-421"))
        for number in 1...3 { await Self.ask(chat, "Question \(number)") }
        let id = try #require(chat.selectedID)
        let reopened = ChatViewModel(service: service, store: ConversationStore(container: container))
        reopened.select(id)
        reopened.summarizeNow()
        try await ChatPipelineTests.waitUntil { service.requests.contains { ChatBudgetTests.isSummaryRequest($0.turns) } }
        #expect(service.requests.last?.turns.first?.content?.contains("SUMMARY-421") == true)
        try memory.delete(item)
        await reopened.waitUntilIdle()
        #expect(reopened.chatRecords[id]?.summary == nil)
        let data = try #require(reopened.selectedConversation?.recordJSON)
        #expect(!String(decoding: data, as: UTF8.self).contains("SUMMARY-421"))
    }

    /// Tools ended: the note stays on the turn it was added to, so the
    /// next question's request still extends the answer's last request.
    @Test func aToolsEndedNoteStaysWhereTheModelReadIt() async throws {
        let service = ScriptedEngineService(replies: [
            .init(content: "", toolCalls: [Self.search("a")]),
            .init(content: "From what it found [1]."),
            .init(content: "Sure."),
        ])
        let (chat, _) = try ChatViewModelTests.viewModel(service, tools: StubToolbox())
        chat.maxToolRounds = 1
        chat.setWebEnabled(true)
        await Self.ask(chat, "Find it")
        await Self.ask(chat, "Thanks")

        let id = try #require(chat.selectedID)
        let record = try #require(chat.chatRecords[id])
        #expect(record.rewrites.isEmpty)
        #expect(Self.expectEachRequestExtendsTheLast(service, record) == 2)
        let tool = try #require(service.requests[2].turns.first { $0.role == .tool })
        #expect(tool.content?.hasSuffix(ChatViewModel.toolsWithdrawnNote) == true)
    }

    // MARK: Rewrites

    @Test func turningWebOffIsARewriteWithItsReason() async throws {
        let service = ScriptedEngineService(replies: [
            .init(content: "", toolCalls: [Self.search("a")]),
            .init(content: "On sale [1]."),
            .init(content: "Without the web: no idea."),
            .init(content: "Still none."),
        ])
        let (chat, _) = try ChatViewModelTests.viewModel(service, tools: StubToolbox())
        chat.setWebEnabled(true)
        await Self.ask(chat, "Is it on sale?")
        chat.setWebEnabled(false)
        await Self.ask(chat, "And next week?")
        await Self.ask(chat, "Any guess?")

        let id = try #require(chat.selectedID)
        let record = try #require(chat.chatRecords[id])
        #expect(record.rewrites == ["Tools were turned on or off."])
        #expect(Self.expectEachRequestExtendsTheLast(service, record) == 2)
        #expect(service.requests[2].options.tools.isEmpty)
        #expect(service.requests[2].turns[0].content?.contains("Use the tools.") == false)
    }

    @Test func regeneratingRewindsTheRecord() async throws {
        let service = ScriptedEngineService(replies: [.init(content: "One."), .init(content: "Two.")])
        let (chat, _) = try ChatViewModelTests.viewModel(service)
        await Self.ask(chat, "Pick a number")
        chat.regenerate()
        await chat.waitUntilIdle()

        let id = try #require(chat.selectedID)
        let record = try #require(chat.chatRecords[id])
        #expect(record.events.contains(.rewind(from: 1)))
        #expect(record.rewrites.isEmpty)
        // The date note on the question stays; the answer is written again.
        #expect(service.requests[1].turns == service.requests[0].turns)
        #expect(chat.messages.last?.content == "Two.")
    }

    @Test func aCutOffAnswersNotesAreARewriteWithItsReason() async throws {
        let service = ScriptedEngineService(replies: [
            .init(content: "", reasoning: ChatViewModelTests.longThinking, chunk: 400, finish: .length),
            .init(content: "Use a binary search."),
            .init(content: "Sure."),
        ])
        let (chat, _) = try ChatViewModelTests.viewModel(service)
        await Self.ask(chat, "Fix my search code")
        await Self.ask(chat, "Thanks")

        let id = try #require(chat.selectedID)
        let record = try #require(chat.chatRecords[id])
        #expect(record.rewrites == [ChatRunner.thinkingNotesDropped])
        #expect(!record.rewrites.contains(ChatRecord.unexplained))
    }

    /// When no summary can be written (here the model writes none), the
    /// oldest results are shortened instead, and that is logged.
    @Test func toolResultsShortenedToFitAreARewriteWithItsReason() async throws {
        let rounds = 8
        let service = ScriptedEngineService(
            replies: (1...rounds).map { .init(content: "", toolCalls: [Self.search("q\($0)")]) }
                + [.init(content: "Here is all of it [1].")],
            chooser: { turns, _ in ChatBudgetTests.isSummaryRequest(turns) ? .init(content: "") : nil })
        let (chat, _) = try ChatViewModelTests.viewModel(service, tools: GrowingToolbox(size: 20_000))
        chat.setWebEnabled(true)
        await Self.ask(chat, "Read them all")

        let id = try #require(chat.selectedID)
        let record = try #require(chat.chatRecords[id])
        #expect(!record.rewrites.isEmpty)
        #expect(record.rewrites.allSatisfy { $0 == "Older tool results were shortened to fit." })
        Self.expectEachRequestExtendsTheLast(service, record)
    }

    // MARK: Attachments

    @Test func earlierFilesStayAsSentUntilTheChatIsSummarized() async throws {
        let folder = try FindTempFolder()
        let budget = ChatAttachment.characterBudget(for: .gemma4_12b)
        let service = ScriptedEngineService(fallback: .init(content: "Read."), chooser: ChatBudgetTests.summarizer)
        let (chat, _) = try ChatAttachmentFlowTests.viewModel(service)
        // Two such files fit as sent; with the third the request reaches
        // the summary trigger (about 92,000 characters on Gemma).
        for name in ["a.txt", "b.txt", "c.txt"] {
            let file = try folder.write(name, String(repeating: "x", count: budget))
            chat.draft = "Read \(name)"
            chat.attach([file])
            await chat.waitForAttachments()
            chat.send()
            await chat.waitUntilIdle()
        }

        let id = try #require(chat.selectedID)
        let record = try #require(chat.chatRecords[id])
        // The second request repeats the first file whole.
        let firstFile = try #require(service.requests[0].turns[1].content)
        #expect(service.requests[1].turns[1].content == firstFile)
        // The third does not fit as it is: the older messages are
        // summarized, the newest file stays whole, and nothing is shortened.
        let third = try #require(service.requests.last)
        #expect(record.summary != nil)
        #expect(third.turns[1].content?.hasPrefix(ChatRequestBuilder.summaryHeading) == true)
        #expect(third.turns.contains { $0.content?.contains("c.txt") == true })
        #expect(record.rewrites.isEmpty)
        Self.expectEachRequestExtendsTheLast(service, record)
    }

    // MARK: The check itself

    @Test func extendingMeansTheSameTurnsThenMore() {
        let system = ChatTurn(role: .system, content: "S")
        let user = ChatTurn(role: .user, content: "Q")
        #expect(ChatRecord.extends([system, user], [system, user]))
        #expect(ChatRecord.extends([system, user, ChatTurn(role: .assistant, content: "A")], [system, user]))
        // The last turn may grow at its end (a note), not change.
        #expect(ChatRecord.extends([system, ChatTurn(role: .user, content: "Q\n\nnote")], [system, user]))
        #expect(!ChatRecord.extends([system, ChatTurn(role: .user, content: "q")], [system, user]))
        #expect(!ChatRecord.extends([ChatTurn(role: .system, content: "S2"), user], [system, user]))
        #expect(!ChatRecord.extends([system], [system, user]))
    }
}

private final class FileRenderCount: Sendable {
    private let value = Mutex(0)
    func tick() { value.withLock { $0 += 1 } }
    var total: Int { value.withLock { $0 } }
}

@MainActor
@Suite struct ChatAttachmentPrefixTests {
    private func makeChat(size: Int, isPrivate: Bool = false, wide: Bool = false) async throws
        -> (ChatViewModel, ScriptedEngineService, Conversation, StoredMessage) {
        let store = ConversationStore(container: try AppModelContainer.inMemory())
        let thread = try store.createConversation(model: .gemma4_12b, isPrivate: isPrivate)
        let text = String(repeating: "Synthetic stock report. \n", count: size / 25) + "tail-tag"
        let file = try store.append(to: thread, role: .user, content: "Check the caf\u{e9} report.") {
            $0.attachments = [.init(filename: "sample.txt", kind: .document, byteCount: Int64(text.utf8.count), text: text)]
        }
        try store.append(to: thread, role: .assistant, content: "Which part?")
        let service = ScriptedEngineService(options: [.init(model: .gemma4_12b, availability: .ready,
                                                            textContextCeiling: wide ? 65_536 : nil, seesImages: wide)])
        let chat = ChatViewModel(service: service, store: store)
        if wide {
            chat.start()
            try await ChatPipelineTests.waitUntil { chat.option(for: .gemma4_12b)?.textContextCeiling == 65_536 }
        }
        chat.select(thread.id)
        return (chat, service, thread, file)
    }

    #if DEBUG
    @Test func returningToPublicAfterPrivateRequiresOneNewRender() async throws {
        let (chat, service, thread, _) = try await makeChat(size: 16_000)
        await ChatRecordTests.ask(chat, "Read the file.")
        let first = try #require(service.requests.first?.turns.first { $0.role == .user }?.content)
        #expect(chat.chatRecords[thread.id]?.lastRequest?.document != nil)
        chat.setPrivate(true)
        #expect(chat.chatRecords[thread.id]?.lastRequest?.document == nil)
        chat.setPrivate(false)
        let count = FileRenderCount()
        await ChatRequestBuilder.$didRenderAttachment.withValue({ count.tick() }) {
            await ChatRecordTests.ask(chat, "Continue.")
            await ChatRecordTests.ask(chat, "One more question.")
        }
        #expect(count.total == 1)
        let current = try #require(service.requests.last?.turns.first { $0.role == .user }?.content)
        #expect(current.utf8.elementsEqual(first.utf8))
    }

    @Test func unchangedFileRendersOnceAcrossRealRunnerRequests() async throws {
        let (chat, service, thread, file) = try await makeChat(size: 20_000)
        let count = FileRenderCount()
        await ChatRequestBuilder.$didRenderAttachment.withValue({ count.tick() }) {
            await ChatRecordTests.ask(chat, "List the reported items.")
            #expect(count.total == 1)
            await ChatRecordTests.ask(chat, "Give me a shorter answer.")
            #expect(count.total == 1)
        }
        let requests = service.requests
        try #require(requests.count == 2)
        let first = try #require(requests[0].turns.first { $0.role == .user }?.content)
        let again = try #require(requests[1].turns.first { $0.role == .user }?.content)
        let expected = ChatAttachment.modelContent(message: file.content, attachments: file.attachments, budget: 32_000)
        #expect(first.utf8.elementsEqual(expected.utf8))
        #expect(again.utf8.elementsEqual(first.utf8))
        #expect(ChatRecord.extends(requests[1].turns, requests[0].turns))
        let saved = try #require(thread.recordJSON)
        #expect(!String(decoding: saved, as: UTF8.self).contains("tail-tag"))
        #expect(try JSONDecoder().decode(ChatRecord.self, from: saved).lastRequest == nil)
    }

    @Test func switchingChatsAndStoppingNeverReplaysDraftsOrOldFileText() async throws {
        let (chat, service, thread, file) = try await makeChat(size: 20_000)
        await ChatRecordTests.ask(chat, "Summarize the report.")
        chat.draft = "Unsent A"
        chat.newChat()
        await ChatRecordTests.ask(chat, "Explain friction in a sentence.")
        chat.draft = "Unsent B"
        let count = FileRenderCount()
        try await ChatRequestBuilder.$didRenderAttachment.withValue({ count.tick() }) {
            chat.select(thread.id)
            #expect(chat.draft == "Unsent A")
            #expect(service.requests.count == 2)
            service.enqueue(.init(content: "Delayed answer", delay: .seconds(10)))
            chat.draft = "Continue the review."
            chat.send()
            try await ChatPipelineTests.waitUntil { service.requests.count == 3 }
            chat.stop()
            await chat.waitUntilIdle()
            #expect(count.total == 0)
            var files = file.attachments
            files[0].text = files[0].text.replacingOccurrences(of: "tail-tag", with: "new-file")
            file.attachments = files
            await ChatRecordTests.ask(chat, "Read the latest version.")
            #expect(count.total == 1)
        }
        let sent = service.requests.map { $0.turns.compactMap(\.content).joined() }
        try #require(sent.count == 4)
        #expect(!sent.contains { $0.contains("Unsent") || $0.contains("Delayed answer") })
        #expect(!sent[1].contains("tail-tag"))
        #expect(sent[2].contains("tail-tag") && !sent[2].contains("friction"))
        #expect(sent[3].contains("new-file") && !sent[3].contains("tail-tag"))
    }

    @Test func editsInvalidateEvenWhenSwiftStringsCompareEqual() async throws {
        let (chat, service, _, file) = try await makeChat(size: 20_000)
        await ChatRecordTests.ask(chat, "Check quantities.")
        let count = FileRenderCount()
        await ChatRequestBuilder.$didRenderAttachment.withValue({ count.tick() }) {
            let original = file.content
            file.content = "Check the cafe\u{301} report."
            #expect(original == file.content)
            #expect(!original.utf8.elementsEqual(file.content.utf8))
            await ChatRecordTests.ask(chat, "Read that line.")
            #expect(count.total == 1)
            var files = file.attachments
            files[0].text = files[0].text.replacingOccurrences(of: "tail-tag", with: "next-tag")
            file.attachments = files
            await ChatRecordTests.ask(chat, "What changed?")
            #expect(count.total == 2)
        }
        let requests = service.requests
        try #require(requests.count == 3)
        let changed = try #require(requests[1].turns.first { $0.role == .user }?.content)
        #expect(changed.utf8.elementsEqual(changed.decomposedStringWithCanonicalMapping.utf8))
        #expect(changed.contains("tail-tag"))
        let newest = try #require(requests.last?.turns.first { $0.role == .user }?.content)
        #expect(newest.contains("next-tag") && !newest.contains("tail-tag"))
    }

    @Test func privateFollowUpsAndChangedRenderingInputsUseFreshText() async throws {
        let (privateChat, _, _, _) = try await makeChat(size: 16_000, isPrivate: true)
        let count = FileRenderCount()
        await ChatRequestBuilder.$didRenderAttachment.withValue({ count.tick() }) {
            await ChatRecordTests.ask(privateChat, "Review it.")
            await ChatRecordTests.ask(privateChat, "What else?")
        }
        #expect(count.total == 2)
        let (chat, _, thread, file) = try await makeChat(size: 40_000)
        await ChatRecordTests.ask(chat, "Read it.")
        var record = try #require(chat.chatRecords[thread.id])
        let renders = FileRenderCount()
        func build(_ model: AppModel = .gemma4_12b, window: Int = 32_768, vision: Bool = false,
                   limit: Int = .max) -> ChatRequestBuilder.Request {
            let budget = ContextBudget(model: model, listed: window, textContextCeiling: window)
            return ChatRequestBuilder.$didRenderAttachment.withValue({ renders.tick() }) {
                ChatRequestBuilder.request(messages: thread.orderedMessages, record: record, model: model,
                                           seesImages: vision, budget: budget, characters: limit)
            }
        }
        #expect(build().turns[1].content?.contains("tail-tag") == false)
        #expect(renders.total == 0)
        #expect(build(window: 65_536).turns[1].content?.contains("tail-tag") == true)
        _ = build(.minicpm5_15b)
        _ = build(vision: true)
        #expect(renders.total == 3)
        let shortened = build(limit: 10_000)
        #expect(shortened.shortened == ChatRequestBuilder.attachmentsShortened)
        #expect((shortened.turns[1].content?.count ?? 0) < 10_000)
        record.add("A new note.", after: file.index)
        #expect(build().turns[1].content?.hasSuffix("\n\nA new note.") == true)
        record.summarize("Earlier material", through: file.index)
        #expect(!build().turns.contains { $0.content?.contains("Synthetic stock report.") == true })
    }

    #endif

    @Test(.enabled(if: ProcessInfo.processInfo.environment["MFERENCE_ATTACHMENT_RENDER_BENCH"] == "1"))
    func generatedDocumentRenderTimes() async throws {
        for size in [32_000, 100_000] {
            let (chat, _, thread, _) = try await makeChat(size: size, wide: true)
            defer { chat.stopObserving() }
            await ChatRecordTests.ask(chat, "Find the tag.")
            let warm = try #require(chat.chatRecords[thread.id])
            let cold = try JSONDecoder().decode(ChatRecord.self, from: #require(warm.saved))
            let messages = thread.orderedMessages
            let budget = ContextBudget(model: .gemma4_12b, listed: 65_536, textContextCeiling: 65_536)
            let clock = ContinuousClock()
            var samples = [[Int64](), [Int64]()]
            for trial in 0..<14 {
                for index in (trial.isMultiple(of: 2) ? [0, 1] : [1, 0]) {
                    let record = index == 0 ? cold : warm
                    let start = clock.now
                    let result = ChatRequestBuilder.request(messages: messages, record: record, model: .gemma4_12b,
                                                            seesImages: true, budget: budget, characters: budget.characters)
                    let elapsed = start.duration(to: clock.now).components
                    if trial > 0 { samples[index].append(elapsed.seconds * 1_000_000_000 + elapsed.attoseconds / 1_000_000_000) }
                    let actual = try #require(result.turns[1].content)
                    let sent = try #require(warm.lastRequest?.turns[1].content)
                    #expect(actual.contains("tail-tag") && actual.utf8.elementsEqual(sent.utf8))
                }
            }
            print("MF_ATTACHMENT_RENDER chars=\(size) cold_ns=\(samples[0]) warm_ns=\(samples[1])")
        }
    }
}
