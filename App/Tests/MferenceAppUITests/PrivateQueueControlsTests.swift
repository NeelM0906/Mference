#if DEBUG
import Foundation
@testable import MferenceAppCore
@testable import MferenceAppUI
import Testing

@MainActor
@Suite struct PrivateQueueControlsTests {
    enum Change: CaseIterable, Sendable { case parked, summarizing }

    @Test(arguments: Change.allCases)
    func onlyTheVisibleActionMayReleaseAStoppedMessage(_ change: Change) async throws {
        let service = ScriptedEngineService()
        let store = ConversationStore(container: try AppModelContainer.inMemory())
        let chat = ChatViewModel(service: service, store: store)
        let live = LiveChatHarness(chat: chat)
        chat.newChat(isPrivate: true)
        chat.draft = "First question."
        chat.send()
        await chat.waitUntilIdle()
        let owner = try #require(chat.selectedID)
        chat.regenerate()
        try #require(store.isRetrying(owner))
        chat.draft = "Only send this when I ask."
        try #require(live.enqueue(chat.draft))
        let row = try #require(live.queued.first)
        try #require(live.isAnswering && !live.canSendQueuedNow)
        live.steerNow(row.id)
        try #require(live.queued.isEmpty)
        live.stop()
        await chat.waitUntilIdle()
        try #require(live.queued == [row] && !store.isRetrying(owner))
        chat.newChat()
        try #require(live.queued.isEmpty)

        switch change {
        case .parked:
            chat.draft = "Other chat."
            chat.send()
            chat.draft = "Remove this."
            try #require(live.enqueue(chat.draft))
            let other = try #require(live.queued.first)
            try #require(other.id != row.id && chat.queueConversationID == chat.selectedID)
            // A stale Remove must not clear the parked row's held-after-Stop flag.
            live.remove(row.id)
            try #require(live.queued == [other])
            live.remove(other.id)
            try #require(live.queued.isEmpty)
            await chat.waitUntilIdle()
            chat.select(owner)
            try #require(live.queued == [row])
            let before = service.requests.count
            chat.draft = "A different question."
            chat.send()
            await chat.waitUntilIdle()
            #expect(service.requests.count == before + 1)
            #expect(!service.requests.flatMap(\.turns).contains { $0.content?.contains(row.text) == true })
        case .summarizing:
            chat.select(owner)
            try #require(chat.canSummarizeNow && live.queued == [row])
            let before = service.requests.count
            chat.summarizeNow()
            // Stop requested, summary still owns the task until its unwind.
            live.stop()
            try #require(chat.isSummarizing && !live.isAnswering && !live.canSendQueuedNow)
            live.steerNow(row.id)
            #expect(!chat.isGenerating)
            await chat.waitUntilIdle()
            #expect(service.requests.count == before)
        }

        // Once reselected and idle the owner's explicit Send now still works.
        try #require(live.queued == [row] && live.canSendQueuedNow)
        let before = service.requests.count
        live.steerNow(row.id)
        await chat.waitUntilIdle()
        #expect(service.requests.count == before + 1 && live.queued.isEmpty)
        #expect(chat.messages.last(where: { $0.role == .user })?.content == row.text)
    }
}
#endif
