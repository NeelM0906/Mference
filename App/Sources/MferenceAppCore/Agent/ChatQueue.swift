import Foundation

/// A message the person sent while an answer was being written (spec 3.1,
/// busy chat). It waits above the composer and is sent when the answer
/// ends, or goes into the running answer at its next step (Steer).
public struct QueuedMessage: Identifiable, Sendable, Hashable {
    public let id: UUID
    public var text: String
    public var attachments: [ChatAttachment]

    /// The day of “tomorrow” is fixed at Send, even across Stop and Steer.
    let sentAt: Date

    public init(id: UUID = UUID(), text: String, attachments: [ChatAttachment] = []) {
        self.init(id: id, text: text, attachments: attachments, sentAt: .now)
    }

    init(id: UUID = UUID(), text: String, attachments: [ChatAttachment], sentAt: Date) {
        self.sentAt = sentAt
        self.id = id
        self.text = text
        self.attachments = attachments
    }
}

/// How full the model's context was at the chat's last request, for the
/// metrics row's ring (spec 5.4). Token counts are estimates until the
/// engine counts with the model's tokenizer (engine ask E1): show "~".
public struct ContextUsage: Sendable, Hashable {
    /// The model's context window, in tokens.
    public var window: Int
    /// Older messages are summarized from this many tokens.
    public var trigger: Int
    /// The system turn's instructions: base prompt, memory, stored context.
    public var instructions: Int
    /// The tools' instructions and definitions.
    public var tools: Int
    /// The summary of older messages, if any.
    public var summary: Int
    /// The messages sent as they are.
    public var conversation: Int
    /// Only the total is known exactly after preparation. The component
    /// breakdown stays approximate because the template is tokenized as a whole.
    public var measuredPrompt: Int?
    public var isEstimate: Bool { measuredPrompt == nil }
    /// The stored tool results (message indices) this request sent shorter
    /// than they are: cut to head and tail, or shortened to fit. Their full
    /// text stays in the chat.
    public var shortenedResults: Set<Int> = []
    var hasPartialFileText = false

    /// Describes the current context, including when it is a preview on reopen.
    public var partialFileNotice: String? {
        hasPartialFileText
            ? "Only part of the file text is available. Attach the section you want checked."
            : nil
    }

    public var total: Int { measuredPrompt ?? (instructions + tools + summary + conversation) }

    /// The share of the window used, 0...1.
    public var share: Double { window > 0 ? min(1, Double(total) / Double(window)) : 0 }
}
