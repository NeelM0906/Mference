import Foundation

/// The answer being written while tools may still run (board 2, "while it
/// works"). The steps finished so far are on the streaming message.
public struct AnswerProgress: Sendable, Hashable {
    /// When the answer started (the card's elapsed time).
    public var startedAt: Date
    /// What a tool is doing now; nil between tool calls. A web search or a
    /// page being read marks the answer as using the web.
    public var activity: ToolActivity? {
        didSet { if activity?.isWeb == true { usesWeb = true } }
    }
    /// Tools are still offered and the answer text has not started, so
    /// "Answer now" could cut the work short (`ChatRunner` keeps it).
    public var canAnswerNow: Bool
    /// The answer's own text has started streaming: the card gives way to it.
    public var isWriting: Bool
    /// The answer has searched the web or opened a page, or is doing so.
    public private(set) var usesWeb: Bool

    /// Answer now is for web answers only (owner decision): the card's
    /// button and note and the composer's button show it, and asking for it
    /// acts, only while the answer can still stop and has used the web.
    public var offersAnswerNow: Bool { canAnswerNow && usesWeb }

    /// `usesWeb`: the answer carries web steps from before (Answer now on a
    /// cut-off answer).
    public init(startedAt: Date, activity: ToolActivity? = nil, canAnswerNow: Bool = false, isWriting: Bool = false,
                usesWeb: Bool = false) {
        self.startedAt = startedAt
        self.activity = activity
        self.canAnswerNow = canAnswerNow
        self.isWriting = isWriting
        self.usesWeb = usesWeb || activity?.isWeb == true
    }
}

extension ToolActivity {
    /// A web search or a page being read (not the person's files or mail).
    public var isWeb: Bool {
        switch self {
        case .searching, .reading: true
        case .searchingFiles, .readingMail: false
        }
    }
}

extension ChatStep {
    /// A web search or a page read.
    public var isWeb: Bool { kind == .search || kind == .readPage }
}

/// The lines of the "Working on it" card: finished steps, the one in
/// progress, and what Answer now would do.
public struct AnswerProgressText: Sendable, Hashable {
    /// Finished steps, consecutive page reads on one line.
    public var done: [String]
    /// Which lines of `done` are steps that failed (a warning, not a check).
    public var failedLines: Set<Int> = []
    /// The step in progress ("Reading tap.pt"), or "Thinking…".
    public var active: String
    /// The note under the list.
    public var answerNowNote: String

    public init(steps: [ChatStep], activity: ToolActivity?) {
        var lines: [String] = []
        var reads: [String] = []
        func flushReads() {
            guard !reads.isEmpty else { return }
            lines.append("Read " + reads.joined(separator: " · "))
            reads = []
        }
        for step in steps {
            switch step.kind {
            case .readPage:
                let site = step.url.map(Self.site) ?? "a page"
                if !reads.contains(site) { reads.append(site) }
            case .search:
                flushReads()
                lines.append("Searched the web: “\(step.query ?? "")”")
            case .searchFiles:
                flushReads()
                lines.append("Searched your files: “\(step.query ?? "")”")
            case .failed:
                flushReads()
                failedLines.insert(lines.count)
                lines.append(step.detail ?? "A step failed.")
            case .elapsed:
                break
            }
        }
        flushReads()
        done = lines

        switch activity {
        case .searching(let query): active = "Searching the web: “\(query)”"
        case .searchingFiles(let query): active = "Searching your files: “\(query)”"
        case .readingMail(let done, let total):
            active = "Reading your mail: \(done.formatted()) of \(total.formatted())"
        case .reading(let urls):
            var sites: [String] = []
            for site in urls.map(Self.site) where !sites.contains(site) { sites.append(site) }
            active = "Reading " + sites.joined(separator: " · ")
        case nil: active = "Thinking…"
        }

        let pages = steps.filter { $0.kind == .readPage }.count
        if pages > 0 {
            answerNowNote = "Answer now stops searching and writes from the \(pages == 1 ? "page" : "\(pages) pages") it has read."
        } else if steps.contains(where: { $0.kind == .search || $0.kind == .searchFiles }) {
            answerNowNote = "Answer now stops searching and writes from what it has found."
        } else {
            answerNowNote = "Answer now skips the search and answers from what the model knows."
        }
    }

    static func site(_ url: URL) -> String {
        var host = url.host() ?? url.absoluteString
        if host.hasPrefix("www.") { host.removeFirst(4) }
        return host
    }
}
