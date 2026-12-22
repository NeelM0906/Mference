import CryptoKit
import Foundation
import SwiftData

/// Local metadata for the initial Notes question and its direct answer.
/// The exact sent text lives only in the existing user message.
package struct NoteReviewIndex: Codable, Hashable, Sendable {
    package enum Position: Codable, Hashable, Sendable {
        case line(Int)
        case transcript(UUID, TimeInterval)
    }

    package struct Location: Codable, Hashable, Sendable {
        package let note: UUID
        package let kind: String
        package let position: Position

        package init(note: UUID, kind: String, position: Position) {
            self.note = note
            self.kind = kind
            self.position = position
        }
    }

    /// A picker value. Never encoded into the chat record.
    package struct Selection: Sendable {
        let location: Location
        let text: String

        package init(location: Location, text: String) {
            self.location = location
            self.text = text
        }
    }

    struct Entry: Codable, Hashable, Sendable {
        let location: Location
        let start: Int
        let length: Int
        let rawDigest: Data
    }

    struct Draft: Sendable {
        let entries: [Entry]
        let messageDigest: Data

        // Work backwards over known picker values. Never discover a source
        // by searching user text for something resembling a label.
        init?(_ selected: [Selection], text: String) {
            guard !selected.isEmpty, Set(selected.map(\.location)).count == selected.count else { return nil }
            let bytes = Data(text.utf8)
            var end = bytes.count
            var spans = [Entry]()
            for (offset, source) in selected.enumerated().reversed() {
                let body = Data(ToolEvidenceText.escapingControls(source.text).utf8)
                let header = Data("\n\n[Source \(offset + 1)] ".utf8)
                let start = end - body.count
                guard !body.isEmpty, start >= header.count, bytes[start..<end] == body,
                      bytes[(start - header.count)..<start] == header else { return nil }
                spans.append(Entry(location: source.location, start: start, length: body.count,
                                   rawDigest: Self.hash(source.text)))
                end = start - header.count
            }
            entries = Array(spans.reversed())
            messageDigest = Self.hash(text)
        }

        // The request builder can append one app-owned clock to the saved
        // question. Never infer that boundary from the person's text.
        @MainActor
        func matches(_ rendered: String, question: StoredMessage, record: ChatRecord) -> Bool {
            guard question.index == 0, question.role == .user,
                  Self.hash(question.content) == messageDigest else { return false }
            let notes = record.notes[question.index] ?? []
            if notes.isEmpty { return rendered.utf8.elementsEqual(question.content.utf8) }
            let clock = ChatSystemPrompt.dateNote(now: question.createdAt)
            guard notes.count == 1, notes[0].utf8.elementsEqual(clock.utf8),
                  record.knownDate?.utf8.elementsEqual(clock.utf8) == true,
                  ChatSystemPrompt.dateAnchor(for: question) == question.index else { return false }
            return rendered.utf8.elementsEqual((question.content + "\n\n" + clock).utf8)
        }

        static func hash(_ text: String) -> Data { Data(SHA256.hash(data: Data(text.utf8))) }
    }

    private struct Binding: Codable, Hashable, Sendable {
        let version: Int
        let chat: UUID
        let user: UUID
        let answer: UUID
        let entries: [Entry]
        let questionDigest: Data
        let answerDigest: Data
    }

    private let binding: Binding
    private let checksum: Data
    var answerID: UUID { binding.answer }

    struct Metadata: Decodable {
        let editedReviewMessageID: UUID?
        let noteReview: NoteReviewIndex?
    }

    static func saved(in data: Data) -> Metadata? {
        try? JSONDecoder().decode(Metadata.self, from: data)
    }

    // Consistency check only. The app's picker is the authority, never a
    // generated label, an encoded URL or a hash supplied in the message.
    private static func checksum(of binding: Binding) -> Data? {
        let encoder = JSONEncoder()
        encoder.outputFormatting = .sortedKeys
        guard let data = try? encoder.encode(binding) else { return nil }
        return Data(SHA256.hash(data: data))
    }

    @MainActor
    init?(draft: Draft, conversation: Conversation, user: UUID) {
        let rows = conversation.orderedMessages
        guard rows.count == 2, rows[0].id == user, rows[1].finish == .stop else { return nil }
        let value = Binding(version: 1, chat: conversation.id, user: user, answer: rows[1].id,
                            entries: draft.entries, questionDigest: draft.messageDigest,
                            answerDigest: Draft.hash(rows[1].content))
        guard let digest = Self.checksum(of: value) else { return nil }
        binding = value
        checksum = digest
        guard read(conversation, rows: rows) != nil else { return nil }
    }

    /// Valid only during this inspection. No additional copy is persisted.
    package struct Reading {
        let bytes: Data
        let entries: [Entry]
        package var count: Int { entries.count }

        package func location(_ number: Int) -> Location? {
            guard number > 0, number <= count else { return nil }
            return entries[number - 1].location
        }

        package func sentText(_ number: Int, matching current: Selection) -> String? {
            guard location(number) == current.location else { return nil }
            let entry = entries[number - 1]
            guard entry.rawDigest == Draft.hash(current.text) else { return nil }
            let span = bytes[entry.start..<(entry.start + entry.length)]
            guard span.elementsEqual(ToolEvidenceText.escapingControls(current.text).utf8) else { return nil }
            return String(data: span, encoding: .utf8)
        }
    }

    @MainActor
    func read(_ conversation: Conversation, rows: [StoredMessage]) -> Reading? {
        guard binding.version == 1, !conversation.isDeleted, conversation.modelContext != nil,
              binding.chat == conversation.id, conversation.isPrivate, !conversation.webEnabled,
              rows.count >= 2, !rows[0].isDeleted, !rows[1].isDeleted,
              rows[0].conversation === conversation, rows[1].conversation === conversation,
              rows[0].index == 0, rows[1].index == 1,
              rows[0].id == binding.user, rows[1].id == binding.answer,
              rows[0].roleRawValue == ChatTurn.Role.user.rawValue, rows[1].role == .assistant,
              rows[0].attachmentsJSON == nil, rows[1].toolCallsJSON == nil,
              rows[1].citationsJSON == nil, rows[1].finish == .stop, !rows[1].content.isEmpty,
              Draft.hash(rows[0].content) == binding.questionDigest,
              Draft.hash(rows[1].content) == binding.answerDigest,
              Self.checksum(of: binding) == checksum else { return nil }
        let bytes = Data(rows[0].content.utf8)
        var seen = Set<Location>()
        var end: Int?
        for (offset, entry) in binding.entries.enumerated() {
            let header = Data("\n\n[Source \(offset + 1)] ".utf8)
            guard seen.insert(entry.location).inserted, entry.start >= header.count,
                  entry.start < bytes.count, entry.length > 0, entry.length <= bytes.count - entry.start,
                  end == nil || end == entry.start - header.count,
                  bytes[(entry.start - header.count)..<entry.start] == header else { return nil }
            end = entry.start + entry.length
        }
        guard end == bytes.count else { return nil }
        return Reading(bytes: bytes, entries: binding.entries)
    }
}

extension ChatViewModel {
    package func noteReview(for answer: ChatMessageItem) -> NoteReviewIndex.Reading? {
        guard !isGenerating, isPrivate, !webEnabled, !filesEnabled,
              !answer.isStreaming, answer.role == .assistant, answer.finish == .stop,
              let id = selectedID, let record = chatRecords[id], record.editedReviewMessageID == nil,
              let index = record.noteReview, index.answerID == answer.id,
              permissionMode == .readOnly, let chat = selectedConversation, !store.isRetrying(id),
              let saved = chat.recordJSON, let metadata = NoteReviewIndex.saved(in: saved),
              metadata.editedReviewMessageID == nil, metadata.noteReview == index else { return nil }
        let rows = store.history(in: chat)
        guard let reading = index.read(chat, rows: rows),
              rows[1].content.utf8.elementsEqual(answer.content.utf8) else { return nil }
        return reading
    }
}
