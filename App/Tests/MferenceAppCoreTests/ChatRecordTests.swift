import Foundation
@testable import MferenceAppCore
import SwiftData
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

    @Test func aNewDayAndAMemoryChangeArriveAsNotesNotARewrite() async throws {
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
        #expect(record.rewrites.isEmpty)
        #expect(Self.expectEachRequestExtendsTheLast(service, record) == 1)
        let first = service.requests[0].turns
        let second = service.requests[1].turns
        // Memory as it was is in the system turn, which does not change.
        #expect(second[0] == first[0])
        #expect(first[0].content?.contains("- I live in Lisbon.") == true)
        #expect(first[0].content?.contains("vegetarian") == false)
        // The change and the new day are notes on the new question.
        let question = try #require(second.last?.content)
        #expect(question.hasPrefix("Dinner ideas?\n\n"))
        #expect(question.contains("- I am vegetarian."))
        #expect(question.hasSuffix(ChatSystemPrompt.dateNote(now: Self.day2)))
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
        let budget = ChatAttachment.characterBudget(for: .quick)
        let service = ScriptedEngineService(fallback: .init(content: "Read."), chooser: ChatBudgetTests.summarizer)
        let (chat, _) = try ChatAttachmentFlowTests.viewModel(service)
        // Two such files fit as sent; with the third the request reaches
        // the summary trigger (about 92,000 characters on Quick).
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
