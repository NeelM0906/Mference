import Foundation
import Observation

/// A live plugin as one answer found it, with the tools it could bring
/// (`ToolRegistry.registerLive(_:)`).
public struct LivePlugin: Sendable, Hashable {
    public let id: String
    public let revision: String
    public let tools: [ToolSpec]

    func tool(_ spec: ToolSpec) -> LiveTool { LiveTool(plugin: id, revision: revision, spec: spec) }
}

extension LivePlugin {
    /// `plugin` as it is now, with every tool it has.
    init(_ plugin: any ToolPlugin) {
        self.init(id: plugin.id, revision: plugin.revision, tools: plugin.tools)
    }
}

/// A tool of a live plugin as one answer found it. What a chat allows, and
/// an answer in progress, belong to exactly this: another plugin, account or
/// version of the tool is never the same one, whatever its name.
public struct LiveTool: Sendable, Hashable {
    public let plugin: String
    public let revision: String
    public let spec: ToolSpec
}

/// What one "Allow for this chat" covers.
public enum ToolGrant: Sendable, Hashable {
    /// Every call of a tool; `live` when it is not one of the app's own.
    case tool(String, live: LiveTool? = nil)
    /// The look-ups of a plugin's tools that share a scope, such as one site
    /// (`ToolPlugin.grantScope(for:)`). Never a call that changes something.
    /// It covers any of them, so for a live plugin it ends when one changes
    /// or joins; `live` is nil for the app's own.
    case scope(plugin: String, String, live: LivePlugin? = nil)
}

/// One question to the person before a tool runs, shown in place of the
/// composer (harness spec 3.2).
public struct ToolApprovalRequest: Sendable, Hashable, Identifiable {
    public let id: UUID
    public let conversation: UUID?
    public let toolName: String
    public let pluginID: String
    public let effect: ToolEffect
    /// What the tool will do: a title, one line and a preview. Its boxes
    /// change as the person ticks them (`ToolApprovals.tick`).
    public internal(set) var presentation: ToolPresentation
    /// Offers "Allow for this chat" (never for sends, deletes and purchases).
    public let mayAllowForChat: Bool
    /// What "Allow for this chat" would cover.
    public let grant: ToolGrant

    public init(id: UUID = UUID(), conversation: UUID?, toolName: String, pluginID: String, effect: ToolEffect,
                presentation: ToolPresentation, mayAllowForChat: Bool, grant: ToolGrant? = nil) {
        self.id = id
        self.conversation = conversation
        self.toolName = toolName
        self.pluginID = pluginID
        self.effect = effect
        self.presentation = presentation
        // A grant is kept per chat: without one there is nothing to allow.
        // Ticked boxes are one card's answer, so there is nothing to keep.
        self.mayAllowForChat = mayAllowForChat && !effect.alwaysAsks && conversation != nil
            && presentation.choices?.isEmpty != false
        self.grant = grant ?? .tool(toolName)
    }
}

/// The person's answer.
public enum ToolApprovalAnswer: String, Sendable, Hashable, Codable {
    /// Return: run this call.
    case approveOnce
    /// Run this call and later calls the same grant covers in this chat.
    case allowForChat
    /// Escape or Don't allow: the person said no.
    case decline
    /// Nobody answered: Stop, the chat closed, or the asking task was
    /// cancelled. Never logged as the person's decision.
    case cancelled

    public var approves: Bool { self == .approveOnce || self == .allowForChat }
}

/// The person's answer, with the boxes they ticked when the card had any.
public struct ToolApprovalReply: Sendable, Hashable {
    public var answer: ToolApprovalAnswer
    public var chosen: Set<String>?

    public init(_ answer: ToolApprovalAnswer, chosen: Set<String>? = nil) {
        self.answer = answer
        self.chosen = chosen
    }
}

/// What the call pipeline needs from approvals, from any task.
public protocol ToolApprovalAsking: Sendable {
    /// Whether the person chose "Allow for this chat" for this grant.
    func approvalGranted(_ grant: ToolGrant, conversation: UUID?) async -> Bool
    /// Asks and waits. A cancelled task gets `.cancelled`.
    func requestApproval(_ request: ToolApprovalRequest) async -> ToolApprovalAnswer
    /// The same, with the ticked boxes.
    func requestReply(_ request: ToolApprovalRequest) async -> ToolApprovalReply
}

extension ToolApprovalAsking {
    public func requestReply(_ request: ToolApprovalRequest) async -> ToolApprovalReply {
        ToolApprovalReply(await requestApproval(request))
    }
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
    /// What is allowed for the rest of a chat, by chat.
    public private(set) var grants: [UUID: Set<ToolGrant>] = [:]
    @ObservationIgnored private var waiting: [UUID: CheckedContinuation<ToolApprovalReply, Never>] = [:]
    /// Returns when the person can see a question (App Lock); false when the
    /// asking task was cancelled first.
    @ObservationIgnored private let waitUntilOpen: @MainActor () async -> Bool

    public init(waitUntilOpen: @escaping @MainActor () async -> Bool = { true }) {
        self.waitUntilOpen = waitUntilOpen
    }

    /// The request the composer shows for a chat: its oldest.
    public func current(for conversation: UUID?) -> ToolApprovalRequest? {
        pending.first { $0.conversation == conversation }
    }

    /// For one of the app's own tools.
    public func isAllowedForChat(_ tool: String, in conversation: UUID?) -> Bool {
        isAllowedForChat(.tool(tool), in: conversation)
    }

    public func isAllowedForChat(_ grant: ToolGrant, in conversation: UUID?) -> Bool {
        guard let conversation else { return false }
        return grants[conversation]?.contains(grant) == true
    }

    /// Asks and waits for `answer(_:with:)`. Cancelling the asking task
    /// answers `.cancelled` and removes the request.
    public func ask(_ request: ToolApprovalRequest) async -> ToolApprovalAnswer {
        await askForReply(request).answer
    }

    func askForReply(_ request: ToolApprovalRequest) async -> ToolApprovalReply {
        if Task.isCancelled { return ToolApprovalReply(.cancelled) }
        // The same grant may be given while this waits, so it is looked up after.
        guard await waitUntilOpen() else { return ToolApprovalReply(.cancelled) }
        if request.mayAllowForChat, isAllowedForChat(request.grant, in: request.conversation) {
            return ToolApprovalReply(.approveOnce)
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
    /// answered or is unknown (a second click, a late key press), and for an
    /// approval with none of its boxes ticked: the card then stays.
    @discardableResult
    public func answer(_ id: UUID, with answer: ToolApprovalAnswer) -> Bool {
        guard let index = pending.firstIndex(where: { $0.id == id }) else { return false }
        var ticked: Set<String>?
        if answer.approves, let offered = pending[index].presentation.choices, !offered.isEmpty {
            let on = offered.filter(\.isOn)
            if on.isEmpty { return false }
            ticked = Set(on.map(\.id))
        }
        guard let continuation = waiting.removeValue(forKey: id) else { return false }
        let request = pending.remove(at: index)
        var answer = answer
        if answer == .allowForChat {
            if request.mayAllowForChat, let conversation = request.conversation {
                grants[conversation, default: []].insert(request.grant)
                continuation.resume(returning: ToolApprovalReply(.allowForChat))
                // Other calls waiting in this chat that the grant covers.
                for other in pending where other.conversation == conversation && other.grant == request.grant
                    && other.mayAllowForChat {
                    self.answer(other.id, with: .approveOnce)
                }
                return true
            }
            answer = .approveOnce
        }
        continuation.resume(returning: ToolApprovalReply(answer, chosen: ticked))
        return true
    }

    /// Ticks or unticks a box of a waiting question. Kept with the question,
    /// so a card that is closed and drawn again shows the same ticks, and the
    /// answer covers what the card shows.
    public func tick(_ choice: String, isOn: Bool, in id: UUID) {
        guard let index = pending.firstIndex(where: { $0.id == id }),
              let box = pending[index].presentation.choices?.firstIndex(where: { $0.id == choice }) else { return }
        pending[index].presentation.choices?[box].isOn = isOn
    }

    /// Withdraws everything waiting in a chat (Stop, the chat closed). The
    /// calls are reported as stopped, not as declined by the person.
    public func cancelAll(in conversation: UUID?) {
        for request in pending where request.conversation == conversation {
            answer(request.id, with: .cancelled)
        }
    }

    /// A tool setting changed. Old grants and open cards cannot outlive it.
    /// A scope can cover any of its plugin's tools, so every scope goes too:
    /// at worst the person is asked again.
    func invalidate(tool: String) {
        for (id, granted) in grants {
            grants[id] = granted.filter { grant in
                if case .tool(let name, _) = grant { return name != tool }
                return false
            }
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
    public nonisolated func approvalGranted(_ grant: ToolGrant, conversation: UUID?) async -> Bool {
        await isAllowedForChat(grant, in: conversation)
    }

    public nonisolated func requestApproval(_ request: ToolApprovalRequest) async -> ToolApprovalAnswer {
        await ask(request)
    }

    public nonisolated func requestReply(_ request: ToolApprovalRequest) async -> ToolApprovalReply {
        await askForReply(request)
    }
}
