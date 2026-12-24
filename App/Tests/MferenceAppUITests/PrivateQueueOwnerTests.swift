#if DEBUG
import Foundation
@testable import MferenceAppCore
@testable import MferenceAppUI
import Testing

/// Exercise the production composer callbacks after selection changes.
/// This deliberately retains a once-visible row. It does not drive SwiftUI.
@MainActor
@Suite struct PrivateQueueOwnerTests {
    enum Action: CaseIterable, Sendable { case edit, sendNow, remove }

    @Test(arguments: Action.allCases, [false, true])
    func aStoppedPrivateRetryCannotDonateItsRow(_ action: Action, _ otherIsPrivate: Bool) async throws {
        let service = ScriptedEngineService(fallback: .init(content: "Original answer."))
        let store = ConversationStore(container: try AppModelContainer.inMemory())
        let chat = ChatViewModel(service: service, store: store)
        let live = LiveChatHarness(chat: chat)
        chat.newChat(isPrivate: true)
        chat.draft = "First question."
        chat.send()
        await chat.waitUntilIdle()
        let owner = try #require(chat.selectedID)
        let original = chat.messages.map(\.id)
        try #require(original.count == 2 && service.requests.count == 1)

        // Keep the retry, queue and Stop on one main-actor turn. No fragment
        // can replace the original answer before this cancellation.
        chat.regenerate()
        try #require(live.isAnswering && store.isRetrying(owner))
        let held = "Private follow-up about the garden."
        chat.draft = held
        try #require(live.enqueue(held))
        live.stop()
        await chat.waitUntilIdle()
        try #require(!store.isRetrying(owner) && chat.messages.map(\.id) == original)
        let row = try #require(live.queued.first)
        try #require(row.isEditable && row.text == held && live.canSendQueuedNow)
        let requests = service.requests.count

        let other = try store.createConversation(model: .gemma4_12b, isPrivate: otherIsPrivate)
        chat.select(other.id)
        chat.draft = "Keep this draft."
        try #require(chat.selectedID == other.id && other.id != owner && live.queued.isEmpty)
        try #require(chat.queueConversationID == owner && chat.queuedMessages.first?.id == row.id)
        switch action {
        case .edit:
            if let text = live.edit(row.id) {
                chat.draft = QueuedChatMessage.draftAfterEditing(text, current: chat.draft)
            }
        case .sendNow: live.steerNow(row.id)
        case .remove: live.remove(row.id)
        }
        await chat.waitUntilIdle()

        #expect(chat.draft == "Keep this draft.")
        #expect(chat.selectedID == other.id && chat.messages.isEmpty && live.queued.isEmpty)
        #expect(service.requests.count == requests)
        chat.select(owner)
        #expect(chat.messages.map(\.id) == original)
        #expect(live.queued == [row])
        // Positive control. The same edit must still work for its owner.
        #expect(live.edit(row.id) == held)
        #expect(live.queued.isEmpty)
    }
}
#endif
