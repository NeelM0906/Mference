import Foundation

/// The user's explicit selection. A saved copy has no capability to read
/// the original. Only the live, session-bound SelectedInput can revalidate it.
public struct SelectedSource: Identifiable, Codable, Equatable, Sendable {
    public enum Kind: String, Codable, Sendable { case file, text, note, transcript, mail, event }
    public let id: UUID
    public let kind: Kind
    public let title: String
    public let locator: String
    public let text: String
    public let revision: String
    public let isPartial: Bool

    public init(id: UUID, kind: Kind, title: String, locator: String, text: String,
                revision: String, isPartial: Bool = false) {
        self.id = id
        self.kind = kind
        self.title = title
        self.locator = locator
        self.text = text
        self.revision = revision
        self.isPartial = isPartial
    }

    public static func == (lhs: Self, rhs: Self) -> Bool {
        lhs.id == rhs.id && lhs.kind == rhs.kind && lhs.isPartial == rhs.isPartial &&
            lhs.title.utf8.elementsEqual(rhs.title.utf8) && lhs.locator.utf8.elementsEqual(rhs.locator.utf8) &&
            lhs.text.utf8.elementsEqual(rhs.text.utf8) && lhs.revision.utf8.elementsEqual(rhs.revision.utf8)
    }
}

@MainActor public struct SelectedInput {
    public let source: SelectedSource
    public let validate: @MainActor () async -> Bool

    public init(source: SelectedSource, validate: @escaping @MainActor () async -> Bool) {
        self.source = source
        self.validate = validate
    }
}
