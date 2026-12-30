import Foundation

/// What running one tool call produced.
public struct ToolOutcome: Sendable, Hashable {
    /// The tool message sent back to the model.
    public var content: String
    /// Steps for the disclosure.
    public var steps: [ChatStep]
    /// Sources the answer may cite, numbered for this answer.
    public var citations: [ChatCitation]
    /// Tools not to offer again in this answer, because calling them cannot
    /// help (web search is unavailable, or keeps finding nothing). Other
    /// tools stay; with none left, the model answers.
    public var withdrawnTools: Set<String>
    /// Whether the call moved the work on: the page changed, a field was
    /// filled, a new item was read. Nil says nothing, and the answer goes by
    /// new sources, pages and results (`ToolRoundGuard`).
    public var madeProgress: Bool?
    /// Where the private text in `content` was read, by the name a call that
    /// goes there gives as its destination: the site of the page that was
    /// open, whatever page was asked for. Read both in one step, as a page can
    /// move on by itself. Nil: private everywhere.
    public var readAt: String?
    /// Transient page excerpts for opt-in review. Never encoded in the transcript.
    var webReads: [ReadablePage] = []
    /// Only a successful, unfiltered Calendar window read sets this. Never persisted.
    var calendarBlockingCount: Int?
    /// The tool returned a stop message before completing the requested operation.
    var stoppedBeforeCompletion = false

    // Set by the built-in service only after the local operation succeeds.
    // This says nothing about delivery or external synchronization.
    enum LocalCommit: Sendable, Hashable { case draftPlaced, reminderStored }
    var localCommit: LocalCommit?
    // Only the current, explicitly reviewed draft. Never serialized or inferred from a grant.
    var reviewedDraft = false
    // A successful local save supplies this transient field. The pipeline
    // clears it unless that exact title was shown and approved on this call.
    var savedItemTitle: String?

    public init(content: String, steps: [ChatStep] = [], citations: [ChatCitation] = [],
                withdrawnTools: Set<String> = [], madeProgress: Bool? = nil) {
        self.content = content
        self.steps = steps
        self.citations = citations
        self.withdrawnTools = withdrawnTools
        self.madeProgress = madeProgress
    }
}

/// Tools the chat model may call while answering one message (spec 4.5). The
/// web toolbox (`web_search`, `open_page`) is the first; the view model asks
/// for a fresh session per answer so citation numbers start at 1.
public protocol ChatToolbox: Sendable {
    /// A system prompt to put first in the history, if the tools need one.
    func systemPrompt(now: Date) -> String?
    /// The tools offered to the model.
    var definitions: [ToolDefinition] { get }
    /// Runs one call. Never throws: failures become a tool message the model
    /// can read and a `.failed` step.
    func run(_ call: ToolCall) async -> ToolOutcome
    /// Runs one call, reporting what it is doing as it goes (the answer's
    /// step list). Cancelling the task asks the tool to stop and return what
    /// it has so far ("Answer now"). The default reports
    /// nothing and forwards to `run(_:)`.
    func run(_ call: ToolCall, progress: @escaping @Sendable (ToolProgress) -> Void) async -> ToolOutcome
    /// The person's messages in this chat, before the answer's first call:
    /// Web opens a link written there like a search result. The default
    /// does nothing.
    func allowPages(writtenBy texts: [String])
}

extension ChatToolbox {
    public func allowPages(writtenBy texts: [String]) {}

    public func run(_ call: ToolCall, progress: @escaping @Sendable (ToolProgress) -> Void) async -> ToolOutcome {
        await run(call)
    }
}

/// What a tool is doing right now, for the step list while it works.
public enum ToolActivity: Sendable, Hashable {
    /// A web search for this query.
    case searching(String)
    /// These pages are being read.
    case reading([URL])
    /// A search of the person's files (Find).
    case searchingFiles(String)
    /// Messages of the person's mail are being read, so many of so many.
    case readingMail(done: Int, of: Int)
}

/// One progress report from a running tool call.
public enum ToolProgress: Sendable, Hashable {
    /// Work started (it replaces the previous activity).
    case started(ToolActivity)
    /// A step finished; it shows in the list at once. The call's
    /// `ToolOutcome.steps` replace these when the call returns.
    case finished(ChatStep)
}

/// Makes one `ChatToolbox` per answer.
public protocol ChatToolboxProvider: Sendable {
    /// Nil when the tools are unavailable (web off).
    @MainActor func makeToolbox(webEnabled: Bool) -> (any ChatToolbox)?
    /// Called when a chat turns web on or off (start or stop SearXNG).
    @MainActor func webUsageChanged(enabled: Bool)
    /// Web search is opt-in (L7): true until the person has agreed once.
    @MainActor var needsWebConsent: Bool { get }
    /// Records the person's agreement (Settings > Privacy shows it).
    @MainActor func grantWebConsent()
    /// Why web search cannot run right now even with consent ("Offline mode
    /// is on"), shown on the chat's Web toggle; nil when it can.
    @MainActor var webUnavailableReason: String? { get }
}

extension ChatToolboxProvider {
    public var webUnavailableReason: String? { nil }
}
