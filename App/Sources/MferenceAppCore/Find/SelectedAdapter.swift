import Foundation

/// Convert one explicitly selected value into a snapshot. The caller owns
/// permissions and identity. Adapters never resolve references in the input.
public protocol SelectedSourceAdapter {
    associatedtype Input: Sendable

    static func source(_ input: Input, id: UUID) -> SelectedSource?
}

public extension SelectedSourceAdapter {
    /// Compare against an independent selection. Swift String equality folds
    /// canonical equivalents, and a stored revision can be stale or copied.
    static func matches(_ snapshot: SelectedSource, input: Input, id: UUID) -> Bool {
        guard snapshot.id == id, let current = source(input, id: id) else { return false }
        return current.id == id && snapshot.kind == current.kind &&
            snapshot.isPartial == current.isPartial &&
            snapshot.title.utf8.elementsEqual(current.title.utf8) &&
            snapshot.locator.utf8.elementsEqual(current.locator.utf8) &&
            snapshot.revision.utf8.elementsEqual(current.revision.utf8) &&
            snapshot.text.utf8.elementsEqual(current.text.utf8)
    }
}

public enum SelectedTextAdapter: SelectedSourceAdapter {
    /// Keep the full selection, including whitespace and original line endings.
    public static func source(_ text: String, id: UUID) -> SelectedSource? {
        guard !text.utf8.contains(0),
              text.unicodeScalars.contains(where: { !$0.properties.isWhitespace }) else { return nil }
        return SelectedSource(id: id, kind: .text, title: "Selected text", locator: "Full selection",
                              text: text, revision: NoteReviewIndex.Draft.hash(text).base64EncodedString())
    }
}
