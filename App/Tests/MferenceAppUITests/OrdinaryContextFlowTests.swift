#if DEBUG
import Foundation
@testable import MferenceAppCore
@testable import MferenceAppUI
import Testing

/// Exercises the production queue, request builder, disk store and metrics adapter.
/// All token counts and engine durations below are scripted inputs.
@MainActor
@Suite struct OrdinaryContextFlowTests {
    private func extends(_ next: [ChatTurn], _ prior: [ChatTurn]) {
        #expect(ChatRecord.extends(next, prior))
        #expect(next.count == prior.count + 2)
        #expect(Array(next.prefix(prior.count)) == prior)
        for (before, after) in zip(prior, next) {
            #expect(before.content.map { Data($0.utf8) } == after.content.map { Data($0.utf8) })
        }
    }

    @Test(arguments: AppModel.engineModels)
    func queuedEditThenReopenAndFollowUp(_ model: AppModel) async throws {
        let folder = FileManager.default.temporaryDirectory.appending(path: UUID().uuidString)
        defer { try? FileManager.default.removeItem(at: folder) }
        let file = folder.appending(path: "Mference.store")
        let day = Date(timeIntervalSince1970: 1_800_000_000)
        let nextDay = day.addingTimeInterval(86_400)
        let stale = "List the reported items."
        let typed = "Give me a shorter answer."
        let edited = "Second?\n" + typed
        let savedText = ["First?", "One.", edited, "Two."]
        let id: UUID
        let previous: [ChatTurn]
        do {
            let service = ScriptedEngineService(replies: [
                .init(content: "One.", promptTokens: 100, prefillSeconds: 0.25, decodeSeconds: 0.5,
                      cachedPromptTokens: 0),
                .init(content: "Two.", promptTokens: 150, prefillSeconds: 0.25, decodeSeconds: 0.5,
                      cachedPromptTokens: 90)
            ])
            let store = ConversationStore(container: try AppModelContainer.make(at: file))
            let chat = ChatViewModel(service: service, store: store, defaultModel: { model })
            let live = LiveChatHarness(chat: chat)
            chat.now = { day }
            chat.draft = savedText[0]
            chat.send()
            id = try #require(chat.selectedID)
            // No yield until the edited queue item is back in place.
            try #require(live.isAnswering)
            chat.draft = stale
            try #require(live.enqueue(stale))
            let queued = try #require(live.queued.first)
            try #require(queued.isEditable && queued.text == stale)
            chat.draft = typed
            let returned = try #require(live.edit(queued.id))
            chat.draft = QueuedChatMessage.draftAfterEditing(returned, current: chat.draft)
            try #require(live.queued.isEmpty && chat.draft == stale + "\n" + typed)
            chat.draft = chat.draft.replacingOccurrences(of: stale, with: "Second?")
            try #require(live.enqueue(edited))
            try #require(live.queued.map(\.text) == [edited] && chat.draft.isEmpty)
            await chat.waitUntilIdle()

            try #require(chat.errorMessage == nil && live.queued.isEmpty && service.requests.count == 2)
            #expect(chat.messages.map(\.content) == savedText)
            let first = service.requests[0]
            let second = service.requests[1]
            try #require(first.model == model && second.model == model)
            #expect(first.options.tools.isEmpty && second.options.tools.isEmpty)
            #expect(first.turns.map(\.role) == [.system, .user])
            #expect(first.turns.last?.content == savedText[0] + "\n\n" + ChatSystemPrompt.dateNote(now: day))
            extends(second.turns, first.turns)
            #expect(second.turns.suffix(2).compactMap(\.content) == ["One.", edited])
            #expect(!second.turns.contains { $0.content?.contains(stale) == true })
            #expect(chat.chatRecords[id]?.rewrites.isEmpty == true)
            let cache = try #require(live.metrics.cache)
            #expect(cache.lastPrompt == 150 && cache.lastReused == 90 && cache.lastReadNew == 60)
            #expect(cache.chatRead == 250 && cache.chatReused == 90)
            #expect(MetricsFormat.cachePill(cache, style: .compact) == "60% reused")
            #expect(live.metrics.speed?.readingTokensPerSecond == 240)
            previous = second.turns
        }
        do {
            let fresh = ScriptedEngineService(replies: [
                .init(content: "Three.", promptTokens: 220, prefillSeconds: 0.25, decodeSeconds: 0.5,
                      cachedPromptTokens: 0)
            ])
            let store = ConversationStore(container: try AppModelContainer.make(at: file))
            let chat = ChatViewModel(service: fresh, store: store)
            let live = LiveChatHarness(chat: chat)
            chat.now = { nextDay }
            chat.select(id)
            try #require(chat.model == model && fresh.requests.isEmpty && chat.draft.isEmpty)
            #expect(chat.messages.map(\.content) == savedText)
            #expect(live.metrics.context?.isEstimate == true)
            #expect(chat.chatRecords[id]?.rewrites == [ChatRecord.restored])
            #expect(chat.chatRecords[id]?.lastRequest == nil)
            let prior = try #require(live.metrics.cache)
            #expect(prior.lastPrompt == 150 && prior.lastReused == 90)
            #expect(MetricsFormat.cachePill(prior, style: .compact) == "60% reused")
            chat.draft = "Third?"
            chat.send()
            await chat.waitUntilIdle()
            try #require(chat.errorMessage == nil && fresh.requests.count == 1)
            let request = fresh.requests[0]
            try #require(request.model == model && request.options.tools.isEmpty)
            extends(request.turns, previous)
            #expect(request.turns.suffix(2).compactMap(\.content)
                    == ["Two.", "Third?\n\n" + ChatSystemPrompt.dateNote(now: nextDay)])
            #expect(chat.messages.map(\.content) == savedText + ["Third?", "Three."])
            #expect(chat.chatStats?.turns == 3)
            let current = try #require(live.metrics.cache)
            #expect(current.lastReused == 0 && current.lastReadNew == 220)
            #expect(current.chatRead == 470 && current.chatReused == 90)
            #expect(MetricsFormat.cachePill(current, style: .compact) == "0% reused")
            #expect(live.metrics.speed?.readingTokensPerSecond == 880)
            #expect(live.metrics.context?.measuredPrompt == 220)
        }
        let reader = ConversationStore(container: try AppModelContainer.make(at: file))
        let saved = try #require(try reader.conversation(id: id))
        #expect(saved.orderedMessages.map(\.content) == savedText + ["Third?", "Three."])
    }
}
#endif
