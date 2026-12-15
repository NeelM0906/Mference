import Foundation
@testable import MferenceAppCore
import Testing

@Suite struct DocumentCacheTests {
    @Test func privateChatsAndMissingConsentHaveNoDiskPath() {
        #expect(DocumentCache.ticket(for: UUID(), isPrivate: true) == nil)
        #expect(DocumentCache.checkpoint(ticket: nil, model: .quick, inputCharacters: 100_000) == nil)
        let ticket = DocumentCache.Ticket(id: UUID(), epoch: UUID())
        #expect(DocumentCache.checkpoint(ticket: ticket, model: .quick, inputCharacters: 100_000) == nil)
        #expect(DocumentCache.checkpoint(ticket: ticket, model: .qwen4, inputCharacters: 100_000) == nil)
    }
}

@MainActor
@Suite struct LongContextTests {
    @Test(arguments: [AppModel.quick, .qwen4, .minicpm5_15b, .deep, .bonsai27b, .maple, .minicpm5, .minicpm5_1b, .inkling2Mini])
    func longFileRemainsInTheSamePrefix(_ model: AppModel) throws {
        let file = StoredMessage(index: 0, role: .user, content: "Read this.")
        let text = String(repeating: "development ", count: 14_000) + "orchid"
        file.attachments = [.init(filename: "notes.txt", kind: .document, byteCount: Int64(text.count), text: text)]
        let ask = StoredMessage(index: 1, role: .user, content: "Which plant?")
        let budget = ContextBudget(model: model, listed: 262_144, textContextCeiling: 65_536)
        let head = ChatRequestBuilder.request(messages: [file], record: .init(), model: model,
                                               seesImages: false, budget: budget, characters: budget.characters)
        let next = ChatRequestBuilder.request(messages: [file, ask], record: .init(), model: model,
                                               seesImages: false, budget: budget, characters: budget.characters)
        #expect(budget.output == 4_096)
        #expect(head.turns.last?.content?.contains("orchid") == true)
        #expect(next.turns.starts(with: head.turns))
        #expect(next.shortened == nil)
        #expect(ChatAttachment.documentBudget(for: model, window: 32_768) == 32_000)
    }

    @Test func mixedMediaAndOtherModelsStayBounded() {
        let file = StoredMessage(index: 0, role: .user, content: "Read this.")
        file.attachments = [.init(filename: "picture.jpg", kind: .image, byteCount: 1, text: "", imageData: Data([0])),
                            .init(filename: "text.txt", kind: .document, byteCount: 50_000,
                                  text: String(repeating: "a", count: 50_000) + "orchid")]
        let budget = ContextBudget(model: .quick, listed: 262_144, textContextCeiling: 262_144)
        let request = ChatRequestBuilder.request(messages: [file], record: .init(), model: .quick,
                                                  seesImages: true, budget: budget, characters: budget.characters)
        #expect(request.turns.last?.content?.contains("orchid") == false)
        #expect(ChatAttachment.documentBudget(for: .deep, window: 65_536) == 172_032)
        #expect(ChatAttachment.documentBudget(for: .apple, window: 262_144) == 6_000)
    }
}
