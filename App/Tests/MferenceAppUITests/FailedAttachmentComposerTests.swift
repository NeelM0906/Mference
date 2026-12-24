import Foundation
@testable import MferenceAppCore
@testable import MferenceAppUI
import Testing

@MainActor
@Suite struct FailedAttachmentComposerTests {
    @Test func idleKeysDoNotSubmitAFailedAttachment() throws {
        let chat = ChatViewModel(service: ScriptedEngineService(),
                                 store: ConversationStore(container: try AppModelContainer.inMemory()))
        chat.draft = "Check this"
        chat.attach([URL(filePath: "/synthetic/unreadable.key")])
        var keys = BusyComposerKeys()
        for key in [BusyComposerKeys.Key.returnKey, .commandReturn] {
            let action = ComposerSubmit.route(key, isAnswering: false, canSend: chat.canSend,
                                              hasText: true, keys: &keys, at: 1)
            #expect(action == .none)
        }
        #expect(chat.pendingAttachments.count == 1)
        #expect(chat.draft == "Check this")
    }

    @Test(arguments: ["send", "queue", "steer"])
    func failedAttachmentCannotEnterTheBusyQueue(_ path: String) async throws {
        let service = ScriptedEngineService()
        let chat = ChatViewModel(service: service,
                                 store: ConversationStore(container: try AppModelContainer.inMemory()))
        let harness = LiveChatHarness(chat: chat)
        chat.draft = "Initial request"
        chat.send()
        // Stay on the same main-actor turn so the first generation cannot finish here.
        try #require(harness.isAnswering)
        let draft = "  Keep this correction.\n"
        chat.draft = draft
        chat.attach([URL(filePath: "/synthetic/failed.pages")])
        let chips = chat.pendingAttachments
        try #require(chips.count == 1 && chips[0].attachment == nil)
        #expect(!chat.canQueue)
        var keys = BusyComposerKeys()
        if path == "send" {
            chat.send()
        } else {
            let key: BusyComposerKeys.Key = path == "queue" ? .returnKey : .commandReturn
            let action = ComposerSubmit.route(key, isAnswering: harness.isAnswering, canSend: chat.canSend,
                                              hasText: true, keys: &keys, at: 1)
            #expect(action == (path == "queue" ? .queue : .steer))
            if action == .queue { #expect(!harness.enqueue(chat.draft)) }
            if action == .steer { #expect(!harness.steer(chat.draft)) }
        }
        #expect(chat.queuedMessages.isEmpty)
        #expect(chat.draft == draft)
        #expect(chat.pendingAttachments == chips)
        if path == "send" {
            await chat.waitUntilIdle()
            #expect(!chat.canSend)
            #expect(chat.pendingAttachments == chips)
            #expect(chat.draft == draft)
        } else if chat.pendingAttachments == chips {
            chat.removeAttachment(chips[0].id)
            #expect(chat.canQueue)
            #expect(harness.enqueue(chat.draft))
            #expect(chat.queuedMessages.map(\.text) == ["Keep this correction."])
            if let id = chat.queuedMessages.first?.id { chat.removeQueued(id) }
        }
        await chat.waitUntilIdle()
        #expect(service.requests.count == 1)
    }
}
