import Foundation
import MferenceAppCore
import Testing

/// The chat records one numbers-only usage row per finished answer, private
/// chats included, and one "summary" row for Summarize now.
@MainActor
@Suite struct UsageRecordingTests {
    static func log() -> UsageLog { UsageLog(url: UsageLogTests.temporaryURL()) }

    @Test func aFinishedAnswerAddsOneRowWithItsTokens() async throws {
        let service = ChatBudgetTests.service(context: 0, fallback: .init(content: "Sure.", promptTokens: 50,
                                                                          cachedPromptTokens: 10))
        let (chat, _) = try await ChatBudgetTests.chat(service)
        let usage = Self.log()
        chat.usage = usage
        await ChatBudgetTests.ask(chat, "Hello")
        let report = usage.report(.all)
        #expect(report.answers == 1)
        #expect(report.chats == 1)
        #expect(report.models.map(\.model) == [.gemma4_12b])
        #expect(report.totals.reused == 10)
        #expect(report.totals.readFresh == 40)
        #expect(report.totals.written > 0)
        await ChatBudgetTests.ask(chat, "Again")
        #expect(usage.report(.all).answers == 2)
        #expect(usage.report(.all).chats == 1)
    }

    @Test func privateChatsAreCounted() async throws {
        let service = ChatBudgetTests.service(context: 0)
        let (chat, _) = try await ChatBudgetTests.chat(service)
        let usage = Self.log()
        chat.usage = usage
        chat.newChat(isPrivate: true)
        await ChatBudgetTests.ask(chat, "Something private")
        #expect(chat.isPrivate)
        #expect(usage.report(.all).answers == 1)
    }

    @Test func summarizeNowCountsAsASummaryNotAnAnswer() async throws {
        let answer = String(repeating: "c", count: 2_000)
        let service = ChatBudgetTests.service(context: 0, fallback: .init(content: answer))
        let (chat, _) = try await ChatBudgetTests.chat(service)
        let usage = Self.log()
        chat.usage = usage
        for number in 1...3 { await ChatBudgetTests.ask(chat, "Question \(number)") }
        let before = usage.report(.all)
        #expect(before.answers == 3)
        chat.summarizeNow()
        await chat.waitUntilIdle()
        let after = usage.report(.all)
        #expect(after.answers == 3)
        #expect(after.totals.processed > before.totals.processed)
    }

    @Test func withoutALogNothingIsRecorded() async throws {
        let service = ChatBudgetTests.service(context: 0)
        let (chat, _) = try await ChatBudgetTests.chat(service)
        await ChatBudgetTests.ask(chat, "Hello")
        #expect(chat.usage == nil)
    }
}
