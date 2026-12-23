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
    /// Identifies this live read capability even if an adapter reuses a source ID.
    let bindingID = UUID()
    public let source: SelectedSource
    public let validate: @MainActor () async -> Bool
    /// Recheck just the selected identity in the current app state. Never
    /// request permission or open an account in this synchronous check.
    public let isCurrent: @MainActor () -> Bool
    private let hasAccess: (@MainActor () async -> Bool)?

    public init(source: SelectedSource, validate: @escaping @MainActor () async -> Bool) {
        self.init(source: source, isCurrent: { true }, validate: validate)
    }

    public init(source: SelectedSource, isCurrent: @escaping @MainActor () -> Bool,
                hasAccess: (@MainActor () async -> Bool)? = nil,
                validate: @escaping @MainActor () async -> Bool) {
        self.source = source
        self.isCurrent = isCurrent
        self.hasAccess = hasAccess
        self.validate = validate
    }

    /// Cancellation or session replacement returns nil. Report each confirmed
    /// invalid ID immediately so cancellation of a later check can't hide it.
    public static func invalidIDs(in inputs: [Self], onInvalid: @MainActor (UUID) -> Void = { _ in },
                                  sessionIsCurrent: @MainActor () -> Bool) async -> Set<UUID>? {
        guard !Task.isCancelled, sessionIsCurrent() else { return nil }
        var seen = Set<UUID>()
        var invalid = Set<UUID>()
        func record(_ id: UUID, valid: Bool) -> Bool {
            guard !Task.isCancelled, sessionIsCurrent() else { return false }
            guard !valid, invalid.insert(id).inserted else { return true }
            onInvalid(id)
            return !Task.isCancelled && sessionIsCurrent()
        }
        // Reject ambiguous links before consulting any provider.
        for input in inputs where !seen.insert(input.source.id).inserted {
            guard record(input.source.id, valid: false) else { return nil }
        }
        for input in inputs where !invalid.contains(input.source.id) {
            let valid = await input.validate()
            guard record(input.source.id, valid: valid) else { return nil }
        }
        // A later read can suspend while an earlier permission is revoked.
        if inputs.count > 1 {
            for input in inputs where !invalid.contains(input.source.id) {
                guard let check = input.hasAccess else { continue }
                let permitted = await check()
                guard record(input.source.id, valid: permitted) else { return nil }
            }
        }
        // No suspension from this pass through the main actor's decision.
        for input in inputs where !invalid.contains(input.source.id) {
            guard record(input.source.id, valid: input.isCurrent()) else { return nil }
        }
        guard !Task.isCancelled, sessionIsCurrent() else { return nil }
        return invalid
    }
}
