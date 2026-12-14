import Foundation
import Observation

/// One question to the person before a tool runs, shown in place of the
/// composer (harness spec 3.2).
public struct ToolApprovalRequest: Sendable, Hashable, Identifiable {
    public let id: UUID
    public let conversation: UUID?
    public let toolName: String
    public let pluginID: String
    public let effect: ToolEffect
    /// What the tool will do: a title, one line and a preview.
    public let presentation: ToolPresentation
    /// Offers "Allow for this chat" (never for sends and deletes).
    public let mayAllowForChat: Bool

    public init(id: UUID = UUID(), conversation: UUID?, toolName: String, pluginID: String, effect: ToolEffect,
                presentation: ToolPresentation, mayAllowForChat: Bool) {
        self.id = id
        self.conversation = conversation
        self.toolName = toolName
        self.pluginID = pluginID
        self.effect = effect
        self.presentation = presentation
        // A grant is kept per chat: without one there is nothing to allow.
        self.mayAllowForChat = mayAllowForChat && !effect.alwaysAsks && conversation != nil
    }
}

/// The person's answer.
public enum ToolApprovalAnswer: String, Sendable, Hashable, Codable {
    /// Return: run this call.
    case approveOnce
    /// Run this call and later calls of the same tool in this chat.
    case allowForChat
    /// Escape or Don't allow: the person said no.
    case decline
    /// Nobody answered: Stop, the chat closed, or the asking task was
    /// cancelled. Never logged as the person's decision.
    case cancelled

    public var approves: Bool { self == .approveOnce || self == .allowForChat }
}

/// What the call pipeline needs from approvals, from any task.
public protocol ToolApprovalAsking: Sendable {
    /// Whether the person chose "Allow for this chat" for this tool.
    func approvalGranted(tool: String, conversation: UUID?) async -> Bool
    /// Asks and waits. A cancelled task gets `.cancelled`.
    func requestApproval(_ request: ToolApprovalRequest) async -> ToolApprovalAnswer
}

/// Pending tool approvals and "allow for this chat" grants. Kept apart from
/// `PermissionBroker`, which stays about macOS privacy permissions only.
/// Grants live for the app session; the chat's record keeps each question
/// and answer.
@MainActor
@Observable
public final class ToolApprovals {
    /// Waiting requests, oldest first.
    public private(set) var pending: [ToolApprovalRequest] = []
    /// Tools allowed for the rest of a chat, by chat.
    public private(set) var grants: [UUID: Set<String>] = [:]
    @ObservationIgnored private var waiting: [UUID: CheckedContinuation<ToolApprovalAnswer, Never>] = [:]

    public init() {}

    /// The request the composer shows for a chat: its oldest.
    public func current(for conversation: UUID?) -> ToolApprovalRequest? {
        pending.first { $0.conversation == conversation }
    }

    public func isAllowedForChat(_ tool: String, in conversation: UUID?) -> Bool {
        guard let conversation else { return false }
        return grants[conversation]?.contains(tool) == true
    }

    /// Asks and waits for `answer(_:with:)`. Cancelling the asking task
    /// answers `.cancelled` and removes the request.
    public func ask(_ request: ToolApprovalRequest) async -> ToolApprovalAnswer {
        if Task.isCancelled { return .cancelled }
        if request.mayAllowForChat, isAllowedForChat(request.toolName, in: request.conversation) {
            return .approveOnce
        }
        return await withTaskCancellationHandler {
            await withCheckedContinuation { continuation in
                waiting[request.id] = continuation
                pending.append(request)
            }
        } onCancel: {
            Task { @MainActor [weak self] in self?.answer(request.id, with: .cancelled) }
        }
    }

    /// Answers a pending request once. Returns false when it was already
    /// answered or is unknown (a second click, a late key press).
    @discardableResult
    public func answer(_ id: UUID, with answer: ToolApprovalAnswer) -> Bool {
        guard let continuation = waiting.removeValue(forKey: id),
              let index = pending.firstIndex(where: { $0.id == id }) else { return false }
        let request = pending.remove(at: index)
        var answer = answer
        if answer == .allowForChat {
            if request.mayAllowForChat, let conversation = request.conversation {
                grants[conversation, default: []].insert(request.toolName)
                continuation.resume(returning: .allowForChat)
                // Other calls of the same tool waiting in this chat are covered.
                for other in pending where other.conversation == conversation && other.toolName == request.toolName
                    && other.mayAllowForChat {
                    self.answer(other.id, with: .approveOnce)
                }
                return true
            }
            answer = .approveOnce
        }
        continuation.resume(returning: answer)
        return true
    }

    /// Withdraws everything waiting in a chat (Stop, the chat closed). The
    /// calls are reported as stopped, not as declined by the person.
    public func cancelAll(in conversation: UUID?) {
        for request in pending where request.conversation == conversation {
            answer(request.id, with: .cancelled)
        }
    }

    /// A tool setting changed. Old grants and open cards cannot outlive it.
    func invalidate(tool: String) {
        for (id, tools) in grants where tools.contains(tool) {
            grants[id]?.remove(tool)
        }
        for request in pending where request.toolName == tool {
            answer(request.id, with: .cancelled)
        }
    }

    /// Forgets a chat's grants (the person narrowed its mode, or deleted it).
    public func revokeGrants(in conversation: UUID) {
        grants[conversation] = nil
    }
}

extension ToolApprovals: ToolApprovalAsking {
    public nonisolated func approvalGranted(tool: String, conversation: UUID?) async -> Bool {
        await isAllowedForChat(tool, in: conversation)
    }

    public nonisolated func requestApproval(_ request: ToolApprovalRequest) async -> ToolApprovalAnswer {
        await ask(request)
    }
}
