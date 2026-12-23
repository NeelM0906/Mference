import Foundation
import MferenceAppCore

/// A preview for a new ordinary chat. The current list cannot tell us
/// which memories appeared in a previous request.
struct PersonalMemoryPreview {
    private let included: Set<UUID>
    let summary: String?

    init(memories: [MemoryEntry]) {
        let enabled = memories.filter(\.isEnabled)
        let selection = ChatMemoryPrompt.selection(facts: enabled.map(\.text))
        included = Set(selection.indices.map { enabled[$0].id })
        if included.count == enabled.count {
            summary = nil
        } else if enabled.count == 1 {
            summary = "This enabled memory exceeds the limit for a new chat."
        } else {
            summary = "\(included.count) of \(enabled.count) enabled memories fit in a new chat."
        }
    }

    func subtitle(for entry: MemoryEntry) -> String {
        guard entry.isEnabled else { return entry.source + " · Paused" }
        let label = entry.source + " · Enabled"
        guard summary != nil else { return label }
        return label + (included.contains(entry.id) ? " · Fits in a new chat" : " · Outside the chat limit")
    }
}
