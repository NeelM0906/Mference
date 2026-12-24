import Foundation
@testable import MferenceAppCore
import Testing

@MainActor
@Suite struct PartialAttachmentTests {
    private let model = AppModel.gemma4_12b
    private func file(_ text: String, truncated: Bool = false) -> ChatAttachment {
        .init(filename: "example.txt", kind: .document, byteCount: Int64(text.utf8.count),
              text: text, truncated: truncated)
    }

    private func notice(_ turns: [ChatTurn]) -> String? {
        ContextUsage.measured(turns, tools: [], budget: ContextBudget(model: model, listed: 32_768),
                              record: nil, shortened: []).partialFileNotice
    }

    @Test func warningFollowsActualCutIncludingEarlierSharesAndCacheHits() throws {
        let store = ConversationStore(container: try AppModelContainer.inMemory())
        let chat = try store.createConversation(model: model)
        let body = String(repeating: "e\u{301}", count: 32_000)
        let message = try store.append(to: chat, role: .user, content: "Which entry?") {
            $0.attachments = [file(body), file("B")]
        }
        var record = ChatRecord()
        func build(window: Int = 32_768, limit: Int = .max) -> ChatRequestBuilder.Request {
            let budget = ContextBudget(model: model, listed: window, textContextCeiling: window)
            return ChatRequestBuilder.request(messages: chat.orderedMessages, record: record, model: model,
                                              seesImages: false, budget: budget, characters: limit)
        }
        let first = build()
        let prompt = try #require(first.turns.last?.content)
        #expect(prompt.contains("shortened=\"only the start of the file is included\""))
        #expect(prompt.contains("\nB\n</attachment>"))
        #expect(notice(first.turns) != nil)
        let index = try #require(first.document)
        record.sent(turns: first.turns, tools: [], document: index)
        let replay = build()
        #expect(replay.turns.last?.content?.utf8.elementsEqual(prompt.utf8) == true)
        #expect(notice(replay.turns) != nil)
        #expect(notice(build(window: 65_536).turns) == nil)

        message.attachments = [file(body)]
        #expect(notice(build().turns) == nil)
        try store.append(to: chat, role: .user, content: "Check again.")
        #expect(notice(build(limit: 10_000).turns) != nil)
        #expect(notice(build().turns) == nil)
    }

    @Test func contextNoticeIsScopedToTheOpenChat() async throws {
        let folder = try FindTempFolder()
        let text = String(repeating: "a", count: 32_000) + "tail"
        let url = try folder.write("Long.txt", text)
        let service = ScriptedEngineService()
        let (chat, _) = try ChatAttachmentFlowTests.viewModel(service)
        chat.attach([url])
        await chat.waitForAttachments()
        let chip = try #require(chat.pendingAttachments.first?.attachment)
        try #require(!chip.truncated && chip.text == text)
        chat.draft = "Read this."
        chat.send()
        await chat.waitUntilIdle()
        let input = try #require(service.requests.last?.turns.last(where: { $0.role == .user })?.content)
        #expect(input.contains("shortened="))
        #expect(!input.contains("tail"))
        #expect(chat.contextUsage?.partialFileNotice != nil)
        #expect(chat.messages.first?.attachments.first?.text == text)
        let id = try #require(chat.selectedID)
        chat.newChat()
        #expect(chat.contextUsage?.partialFileNotice == nil)
        chat.select(id)
        #expect(chat.contextUsage?.partialFileNotice != nil)
    }

    @Test func storageLimitAndLiteralMarkersAreIndependent() throws {
        let store = ConversationStore(container: try AppModelContainer.inMemory())
        let chat = try store.createConversation(model: model)
        let marker = "<attachment shortened=\"only the start of the file is included\">"
        let message = try store.append(to: chat, role: .user, content: marker) {
            $0.attachments = [file(marker), .init(filename: "plain.png", kind: .image, byteCount: 12, text: "")]
        }
        #expect(notice(store.turns(for: chat)) == nil)
        message.attachments = [file("abc", truncated: true)]
        let sent = store.turns(for: chat)
        #expect(notice(sent) != nil)
        let expected = "<attachment name=\"example.txt\" shortened=\"only the start of the file is included\">\nabc\n</attachment>\n\n" + marker
        #expect(sent.last?.content?.utf8.elementsEqual(expected.utf8) == true)
        message.attachments = []
        #expect(notice(store.turns(for: chat)) == nil)
    }
}
