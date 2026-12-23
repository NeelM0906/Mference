import Foundation

/// Already selected plain text bytes. Reject malformed UTF-8 instead of
/// replacing invalid sequences or falling back to a different encoding.
public enum SelectedUTF8TextAdapter: SelectedSourceAdapter {
    public static func source(_ bytes: Data, id: UUID) -> SelectedSource? {
        guard bytes.count <= SelectedTextAdapter.byteLimit,
              let text = String(validating: bytes, as: UTF8.self) else { return nil }
        return SelectedTextAdapter.source(text, id: id)
    }
}

public extension SelectedSourceAdapter {
    /// Bind an inspected value to the same authorized item for this session.
    /// The picker must return nil if permission or the original identity is
    /// lost. Validate once before adding and again whenever review asks.
    @MainActor static func liveInput(
        _ preview: Input, id: UUID, readCurrent: @escaping @MainActor () async -> Input?
    ) async -> SelectedInput? {
        guard !Task.isCancelled, let snapshot = source(preview, id: id), snapshot.id == id else { return nil }
        let input = SelectedInput(source: snapshot) {
            guard !Task.isCancelled, let current = await readCurrent(), !Task.isCancelled else { return false }
            return Self.matches(snapshot, input: current, id: id)
        }
        guard await input.validate() else { return nil }
        return input
    }
}
