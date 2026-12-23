import Foundation
@testable import MferenceAppCore
@testable import MferenceAppUI
import Testing

@MainActor
@Suite struct AttachmentAdmission66Tests {
    @Test(arguments: [false, true])
    func anAvailableModelChangeCanRetryTheSavedFileWithoutResendingTheDraft(offscreen: Bool) async throws {
        // Synthetic windows and token count. Use the product memory floor, not host RAM.
        let options = AppModel.engineModels.map { model in
            if let reason = EngineService.memoryGateReason(model, physicalMemory: 16 << 30) {
                return ModelOption(model: model, availability: .notInstalled(reason: reason), isMemoryLimited: true)
            }
            return ModelOption(model: model, availability: .ready,
                               contextLength: model == .gemma4_12b ? 4096 : 16384)
        }
        var refusal = ScriptedEngineService.Reply(content: "", error: .requestTooLarge(
            "The prompt uses 4119 tokens and the answer needs 1024 more."))
        refusal.updates = [.prepared(promptTokens: 4119, window: 4096)]
        let service = ScriptedEngineService(options: options, replies: [refusal, .init(content: "Blue.")])
        let container = try AppModelContainer.inMemory()
        let chat = ChatViewModel(service: service, store: ConversationStore(container: container))
        chat.start()
        defer { chat.stopObserving() }
        let deadline = ContinuousClock.now + .seconds(5)
        while chat.isReadingFirstModelList, ContinuousClock.now < deadline {
            try await Task.sleep(for: .milliseconds(5))
        }
        try #require(!chat.isReadingFirstModelList)
        let picker = LiveChatHarness(chat: chat)
        picker.selectModel(.gemma4_12b)
        try #require(chat.model == .gemma4_12b && chat.canRequestReply)
        let url = FileManager.default.temporaryDirectory.appending(path: UUID().uuidString + ".txt")
        defer { try? FileManager.default.removeItem(at: url) }
        let text = "Box colour: blue.\n" + String(repeating: "box ", count: 4096)
        try text.write(to: url, atomically: true, encoding: .utf8)
        chat.draft = "What colour is the box?"
        chat.attach([url])
        await chat.waitForAttachments()
        try #require(chat.canSend)
        chat.send()
        let id = try #require(chat.selectedID)
        if offscreen {
            chat.draft = "Unsaved follow-up"
            chat.newChat()  // Leave before the answer task can run.
        }
        await chat.waitUntilIdle()
        if offscreen {
            #expect(chat.errorMessage == nil && !chat.canRetryAfterError)
            chat.select(id)
            #expect(chat.errorMessage?.contains("4119") != true)
        }
        let question = try #require(chat.messages.last)
        let message = try #require(chat.errorMessage)
        let list = MessageList(model: chat, stepsExpanded: false, harness: picker)
        try #require(chat.messages.count == 1 && question.role == .user)
        try #require(service.requests.count == 1 && message.contains("smaller attachment"))
        #expect(chat.draft == (offscreen ? "Unsaved follow-up" : ""))
        #expect(chat.pendingAttachments.isEmpty)
        #expect(!chat.canAnswerNow && !chat.canRetryAfterError)
        #expect(list.retryAction(for: question) == nil)
        #expect(ErrorLine.retryAction(for: chat, error: message) == nil)
        let saved = try #require(try ConversationStore(container: container).conversation(id: id))
        try #require(saved.orderedMessages.first?.attachments.first?.text.contains("Box colour: blue.") == true)

        if !offscreen { chat.draft = "Unsaved follow-up" }
        picker.selectModel(.swiftQwen4)
        #expect(chat.model == .gemma4_12b && !chat.canRetryAfterError)
        picker.selectModel(.minicpm5_15b)
        try #require(chat.model == .minicpm5_15b && chat.canRequestReply)
        #expect(service.requests.count == 1 && chat.draft == "Unsaved follow-up")
        #expect(chat.canRetryAfterError)
        let afterSwitch = try #require(chat.errorMessage)
        let retry = try #require(ErrorLine.retryAction(for: chat, error: afterSwitch))
        picker.selectModel(.gemma4_12b)
        retry()
        await chat.waitUntilIdle()
        #expect(!chat.canRetryAfterError && service.requests.count == 1)
        picker.selectModel(.minicpm5_15b)
        let current = try #require(chat.errorMessage)
        let recover = try #require(ErrorLine.retryAction(for: chat, error: current))
        recover()
        await chat.waitUntilIdle()
        #expect(service.requests.count == 2 && service.requests.last?.model == .minicpm5_15b)
        #expect(service.requests.last?.turns.last(where: { $0.role == .user })?.content?.contains("Box colour: blue.") == true)
        #expect(chat.messages.first?.id == question.id && chat.messages.last?.content == "Blue.")
        #expect(chat.messages.first?.attachments == question.attachments)
        #expect(!service.requests.flatMap(\.turns).contains { $0.content?.contains("Unsaved follow-up") == true })
        #expect(chat.draft == "Unsaved follow-up" && chat.errorMessage == nil)

        // A refused rewrite must not offer the saved-file error action over a prior answer.
        guard offscreen else { return }
        let committed = chat.messages.map(\.id)
        service.enqueue(refusal)
        chat.regenerate()
        chat.newChat()
        await chat.waitUntilIdle()
        chat.select(id)
        let notice = try #require(chat.errorMessage)
        picker.selectModel(.gemma4_12b)
        #expect(ErrorLine.retryAction(for: chat, error: notice) == nil)
        #expect(chat.messages.map(\.id) == committed && chat.messages.last?.content == "Blue.")
        #expect(chat.draft == "Unsaved follow-up" && service.requests.count == 3)
    }
}
