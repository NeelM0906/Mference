import CryptoKit
import Foundation
@testable import MferenceAppCore
@testable import MferenceEngine
import Testing

@Suite struct DocumentCacheTests {
    @Test(arguments: AppModel.engineModels)
    func privateChatsAndMissingConsentHaveNoDiskPath(_ model: AppModel) {
        #expect(DocumentCache.ticket(for: UUID(), isPrivate: true) == nil)
        #expect(DocumentCache.checkpoint(ticket: nil, model: model, inputCharacters: 100_000) == nil)
        let ticket = DocumentCache.Ticket(id: UUID(), epoch: UUID())
        #expect(DocumentCache.checkpoint(ticket: ticket, model: model, inputCharacters: 100_000) == nil)
    }

    @Test func picoCheckpointEligibilityDisabledPrivateAndDigestScope() throws {
        let suiteName = "DocumentCacheTests.pico.\(UUID().uuidString)"
        let defaults = try #require(UserDefaults(suiteName: suiteName))
        defer { defaults.removePersistentDomain(forName: suiteName) }
        let root = FileManager.default.temporaryDirectory.appending(path: "DocumentCacheTests-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: root) }
        let key = SymmetricKey(size: .bits256)
        let conversation = UUID()

        // Disabled preference blocks both ticket issuance and checkpoint creation.
        #expect(DocumentCache.isEligible(.k2Horizon_3_7b))
        #expect(!DocumentCache.isEligible(.swiftQwen4) && !DocumentCache.isEligible(.museGlimmer30B))
        #expect(DocumentCache.ticket(for: conversation, isPrivate: false, defaults: defaults) == nil)

        // Enable preference: private chats still never receive a ticket.
        defaults.set(true, forKey: DocumentCache.preference)
        #expect(DocumentCache.ticket(for: conversation, isPrivate: true, defaults: defaults) == nil)

        // Regular chat gets a ticket; below threshold or ineligible models return nil.
        let ticket = try #require(DocumentCache.ticket(for: conversation, isPrivate: false, defaults: defaults))
        #expect(DocumentCache.checkpoint(ticket: ticket, model: .k2Horizon_3_7b, inputCharacters: 8_191,
                                         defaults: defaults, rootDirectory: root, keyProvider: { _ in key }) == nil)
        for model in [AppModel.swiftQwen4, .museGlimmer30B] {
            #expect(DocumentCache.checkpoint(ticket: ticket, model: model, inputCharacters: 8_192,
                                             defaults: defaults, rootDirectory: root, keyProvider: { _ in key }) == nil)
        }

        // Pico checkpoint is created and admitted only for its own pinned digest.
        let pico = try #require(DocumentCache.checkpoint(ticket: ticket, model: .k2Horizon_3_7b, inputCharacters: 8_192,
                                                         defaults: defaults, rootDirectory: root, keyProvider: { _ in key }))
        let gemma = try #require(DocumentCache.checkpoint(ticket: ticket, model: .gemma4_12b, inputCharacters: 8_192,
                                                          defaults: defaults, rootDirectory: root, keyProvider: { _ in key }))
        #expect(pico.admitted(for: .k2Horizon_3_7b)?.modelDigest == pico.modelDigest)
        #expect(pico.admitted(for: .gemma4_12b) == nil)
        #expect(pico.admitted(for: .minicpm5_15b) == nil)
        #expect(pico.admitted(for: .swiftQwen4) == nil)
        #expect(pico.admitted(for: nil) == nil)
        #expect(gemma.admitted(for: .k2Horizon_3_7b) == nil)

        // Revoked/mismatched epoch and turning the preference back off both block checkpoints.
        let stale = DocumentCache.Ticket(id: conversation, epoch: UUID())
        #expect(DocumentCache.checkpoint(ticket: stale, model: .k2Horizon_3_7b, inputCharacters: 8_192,
                                         defaults: defaults, rootDirectory: root, keyProvider: { _ in key }) == nil)
        defaults.set(false, forKey: DocumentCache.preference)
        #expect(DocumentCache.checkpoint(ticket: ticket, model: .k2Horizon_3_7b, inputCharacters: 8_192,
                                         defaults: defaults, rootDirectory: root, keyProvider: { _ in key }) == nil)
    }
}

@MainActor
@Suite struct LongContextTests {
    @Test(arguments: AppModel.engineModels)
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
        let budget = ContextBudget(model: .gemma4_12b, listed: 262_144, textContextCeiling: 262_144)
        let request = ChatRequestBuilder.request(messages: [file], record: .init(), model: .gemma4_12b,
                                                  seesImages: true, budget: budget, characters: budget.characters)
        #expect(request.turns.last?.content?.contains("orchid") == false)
        #expect(ChatAttachment.documentBudget(for: .minicpm5_15b, window: 65_536) == 172_032)
        #expect(ChatAttachment.documentBudget(for: .apple, window: 262_144) == 6_000)
    }
}
