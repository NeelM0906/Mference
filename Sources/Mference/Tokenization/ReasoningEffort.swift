import Foundation

/// The request-level reasoning choices. "none" closes the thinking block.
/// `high` is Muse Glimmer's: its template has all four levels, and no off.
public enum QwenReasoningEffort: String, Codable, Sendable, CaseIterable {
    case xhigh, high, medium, low
    case off = "none"
}

extension MFTokenizer {
    /// Whether the rendered prompt leaves the model inside an open thinking
    /// block. Only the actual generation suffix decides, never a marker in the
    /// history or in user text: starting the decoder as thinking after a
    /// closed block would silently discard the visible answer.
    public func startsInThinking(promptIDs: [Int32]) -> Bool {
        if dialect == .gemma {
            if let start = promptIDs.lastIndex(of: channelStartID) {
                let tail = promptIDs[(start + 1)...]
                if !tail.contains(channelEndID) && tail.count <= 4 {
                    let text = decode(Array(tail), skipSpecialTokens: false)
                    if text.hasPrefix("thought\n") { return true }
                }
            }
            return false
        }
        for id in promptIDs.reversed() {
            if id == thinkStartID { return true }
            if id == thinkEndID { return false }
            if !decode([id], skipSpecialTokens: false)
                .trimmingCharacters(in: .whitespacesAndNewlines).isEmpty { break }
        }
        // MiniCPM5's default prompt thinks.
        return dialect == .minicpm
    }
}
