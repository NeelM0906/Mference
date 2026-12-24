import Foundation

/// Writing, sending and deleting have consequences outside the chat. One
/// result row is reserved before starting each operation. Its UUID identifies
/// the operation across Stop and relaunch, independent of the model's call ID.
/// Tool rows use the existing optional finish field, unused by generation.
enum ChatAction: String {
    case pending = "actionPending"
    case settled = "actionSettled"
    /// On a message of the person's, which has no finish of its own.
    static let steeredMark = "steered"

    struct Key: Hashable {
        let tool: String
        let arguments: String

        init(_ call: ToolCall) {
            tool = call.name
            arguments = call.arguments.canonicalText
        }
    }

    enum Retry { case ordinary, rewrite, unknown }

    /// Include older releases' actions, which have no finish marker. Pair
    /// calls to adjacent results in order, even when IDs repeat. An absent
    /// result may mean the app quit before recording an external change.
    @MainActor
    static func retry(in messages: [StoredMessage], tools: [ToolSpec]) -> Retry {
        let lastUser = messages.lastIndex { $0.role == .user } ?? -1
        let tail = messages.dropFirst(lastUser + 1)
        if tail.contains(where: { $0.role == .tool && $0.finishRawValue == pending.rawValue }) {
            return .unknown
        }
        var write = tail.contains { $0.role == .tool && $0.finishRawValue == settled.rawValue }
        for index in tail.indices where messages[index].role == .assistant {
            for (offset, call) in messages[index].toolCalls.enumerated() {
                guard let spec = tools.first(where: { $0.name == call.name }),
                      spec.effect.isWrite else { continue }
                let position = index + offset + 1
                guard messages.indices.contains(position) else { return .unknown }
                let result = messages[position]
                guard result.role == .tool, result.toolCallID == call.id, result.toolName == call.name,
                      result.content != ToolPipeline.stillRunningMessage(spec.title) else { return .unknown }
                write = true
            }
        }
        return write ? .rewrite : .ordinary
    }
}

extension StoredMessage {
    /// A change, send or delete whose result is not known: it was still
    /// running when its answer stopped, or when the app was closed.
    public var isPendingAction: Bool { finishRawValue == ChatAction.pending.rawValue }

    /// The person moved this message into a running answer (Steer), so the
    /// answer's steps stand on both sides of it. Not known for chats from
    /// before 2026-12-24.
    public var isSteered: Bool { role == .user && finishRawValue == ChatAction.steeredMark }
}
