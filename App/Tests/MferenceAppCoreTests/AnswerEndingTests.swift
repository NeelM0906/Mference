import Foundation
import MferenceAppCore
import Testing

/// A long web-research answer ends as a finished answer: the model is told,
/// after tool results, that what it writes is the answer (Quick answers with
/// no thinking channel, so its working notes otherwise land in the answer),
/// and an answer cut at the token cap ends on its last complete line.
@MainActor
@Suite struct AnswerEndingTests {
    static let table = """
        The ten largest cities in Europe by population are led by Istanbul [1].

        | City | Population | Mayor |
        | --- | --- | --- |
        | Istanbul | 15.7 million [1] | Ekrem İmamoğlu [1] |
        | Moscow | 13.1 million [1] | Sergey Sobyanin [1] |
        """
    static let notesTail = """


        ## Key Notes & Corrections

        I should check the mayor of Madrid again, since one page said Almeida and another
        """

    /// Plays Quick after a long tool run: three searches, then the table,
    /// with its working notes after it until the token cap unless the request
    /// tells it the reply is the final answer.
    static func quickLikeService() -> ScriptedEngineService {
        let (note, table, tail) = (ChatViewModel.answerOnlyNote, table, notesTail)
        let calls = (0..<3).map { ToolRoundTests.search("q\($0)") }
        return ScriptedEngineService { turns, _ in
            let lastUser = turns.lastIndex { $0.role == .user } ?? -1
            let searches = turns.indices.filter { $0 > lastUser && turns[$0].role == .tool }.count
            guard searches >= calls.count else { return .init(content: "", toolCalls: [calls[searches]]) }
            let told = turns.last?.content?.contains(note) == true
            return told ? .init(content: table) : .init(content: table + tail, finish: .length)
        }
    }

    @Test func aLongToolRunEndsInTheAnswerNotWorkingNotes() async throws {
        let service = Self.quickLikeService()
        let (chat, container) = try ChatViewModelTests.viewModel(service, tools: GrowingToolbox())
        ToolRoundTests.start(chat, "The 10 largest European cities, with population, mayor and a transit project")
        await chat.waitUntilIdle()

        #expect(chat.errorMessage == nil)
        try #require(service.requests.count == 4)
        let last = try #require(chat.messages.last)
        #expect(last.content == Self.table)
        #expect(last.finish != .length)
        // Every request after tool results carries the note on its last turn;
        // it is never stored.
        for request in service.requests.dropFirst() {
            #expect(request.turns.last?.role == .tool)
            #expect(request.turns.last?.content?.contains(ChatViewModel.answerOnlyNote) == true)
        }
        #expect(service.requests[0].turns.last?.content?.contains(ChatViewModel.answerOnlyNote) == false)
        let stored = try ChatViewModelTests.storedMessages(container)
        #expect(stored.allSatisfy { !$0.content.contains(ChatViewModel.answerOnlyNote) })
    }

    /// When tool use has ended, the tools-withdrawn note stays last.
    @Test func theNoteFollowsTheToolsWithdrawnNote() async throws {
        let service = ScriptedEngineService(replies: [
            .init(content: "", toolCalls: [ToolRoundTests.search("q1")]),
            .init(content: "From what it found [1]."),
        ])
        let (chat, _) = try ChatViewModelTests.viewModel(service, tools: GrowingToolbox())
        chat.maxToolRounds = 1
        ToolRoundTests.start(chat, "Find it")
        await chat.waitUntilIdle()

        try #require(service.requests.count == 2)
        let lastTurn = try #require(service.requests[1].turns.last?.content)
        #expect(lastTurn.hasSuffix(ChatViewModel.answerOnlyNote + "\n\n" + ChatViewModel.toolsWithdrawnNote))
    }

    /// A chat without tools is sent as it was.
    @Test func aChatWithoutToolsGetsNoNote() async throws {
        let service = ScriptedEngineService(replies: [.init(content: "Hello.")])
        let (chat, _) = try ChatViewModelTests.viewModel(service)
        chat.draft = "Say hello"
        chat.send()
        await chat.waitUntilIdle()
        let turns = try #require(service.requests.first?.turns)
        #expect(turns.last?.content?.contains("Say hello") == true)
        #expect(turns.allSatisfy { $0.content?.contains(ChatViewModel.answerOnlyNote) != true })
    }

    @Test func anAnswerCutAtTheCapEndsOnItsLastCompleteSentence() async throws {
        let service = ScriptedEngineService(replies: [.init(
            content: "Paris has 2.1 million people [1].\n\nBerlin has 3.7 million people. Its mayor is Kai",
            finish: .length)])
        let (chat, container) = try ChatViewModelTests.viewModel(service)
        chat.draft = "Write a lot"
        chat.send()
        await chat.waitUntilIdle()

        let last = try #require(chat.messages.last)
        #expect(last.content == "Paris has 2.1 million people [1].\n\nBerlin has 3.7 million people.")
        // Still marked cut off, so the footer says so.
        #expect(last.finish == .length)
        #expect(!last.endedWithoutAnswer)
        #expect(try ChatViewModelTests.storedMessages(container).last?.content == last.content)
    }

    @Test func aCutTableRowIsDropped() {
        let cut = "Intro.\n\n| City | Mayor |\n| --- | --- |\n| Paris | Anne Hidalgo |\n| Berlin | Kai We"
        #expect(CutAnswerEnding.trimmed(cut) == "Intro.\n\n| City | Mayor |\n| --- | --- |\n| Paris | Anne Hidalgo |")
    }

    @Test func aHeadingLeftWithoutItsSectionIsDropped() {
        let cut = "The answer [2].\n\n## Key Notes\n\nI should check the"
        #expect(CutAnswerEnding.trimmed(cut) == "The answer [2].")
    }

    @Test func aCutListItemKeepsItsFinishedSentence() {
        let cut = "- Paris: 2.1 million.[1] Mayor: Anne Hid"
        #expect(CutAnswerEnding.trimmed(cut) == "- Paris: 2.1 million.[1]")
    }

    @Test func anOpenCodeBlockIsClosed() {
        let cut = "Run this:\n\n```\nswift build\nswift te"
        #expect(CutAnswerEnding.trimmed(cut) == "Run this:\n\n```\nswift build\n```")
    }

    @Test func finishedTextIsKept() {
        for text in ["Done.", "Done [3]", "Line one\n", "| a | b |", "Nothing to cut back to"] {
            #expect(CutAnswerEnding.trimmed(text) == text)
        }
    }
}
