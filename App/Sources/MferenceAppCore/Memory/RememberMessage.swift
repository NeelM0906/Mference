import Foundation
import SwiftData

extension MemoryStore {
    package enum RememberResult: Equatable {
        case saved, duplicate, paused, unavailable, invalid
    }

    package static func isUserText(_ item: ChatMessageItem) -> Bool {
        item.role == .user && !item.isStreaming && isOrdinaryText(item.content)
    }

    private static func isOrdinaryText(_ text: String) -> Bool {
        !text.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty
            && !text.contains("\n\nUse only the excerpts below.")
            && !text.contains("\n\n[Source ")
    }

    static func hasUserSource(_ row: StoredMessage) -> Bool {
        // StoredMessage.role defaults unknown values to .user for display.
        guard !row.isDeleted, row.roleRawValue == ChatTurn.Role.user.rawValue,
              row.toolCallsJSON == nil, row.toolCallID == nil, row.toolName == nil,
              row.modelRawValue == nil, let chat = row.conversation,
              !chat.isDeleted, !chat.isPrivate else { return false }
        return true
    }

    func ordinaryMessage(id: UUID) throws -> StoredMessage? {
        let match = FetchDescriptor<StoredMessage>(predicate: #Predicate { $0.id == id })
        guard let row = try context.fetch(match).first, Self.hasUserSource(row),
              Self.isOrdinaryText(row.content), let chat = row.conversation,
              !chat.messages.contains(where: { $0.role == .system }) else { return nil }
        // A review may have been edited and subsequently made nonprivate.
        if let data = chat.recordJSON {
            guard let saved = NoteReviewIndex.saved(in: data), saved.editedReviewMessageID != id else { return nil }
        }
        return row
    }

    /// Re-check the selected chat and the exact original row after the person
    /// has reviewed their wording. Never pull in attachments or nearby turns.
    package func remember(_ item: ChatMessageItem, in chatID: UUID, text: String) throws -> RememberResult {
        guard Self.isUserText(item), let row = try ordinaryMessage(id: item.id),
              row.conversation?.id == chatID, item.content.utf8.elementsEqual(row.content.utf8) else {
            return .unavailable
        }
        let fact = Self.normalized(text)
        guard ChatMemoryPrompt.text(facts: [fact]) != nil else { return .invalid }
        let key = fact.lowercased()
        if let existing = try items().first(where: { $0.text.lowercased() == key }) {
            return existing.isEnabled ? .duplicate : .paused
        }
        guard try learn(fact, from: .message(id: row.id)) != nil else { return .unavailable }
        return .saved
    }
}
