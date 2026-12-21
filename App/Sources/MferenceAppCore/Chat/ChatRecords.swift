import Foundation

// Rich per-message values owned by Chat/Web (U3), stored as JSON `Data` in
// `StoredMessage.stepsJSON` and `StoredMessage.citationsJSON` (CONTRACTS.md:
// features evolve these without a schema migration). Every field added later
// must be optional so older rows still decode.

/// One numbered source an answer cites ("[1]" in the text, a chip below it).
public struct ChatCitation: Sendable, Hashable, Codable, Identifiable {
    /// 1-based number the answer uses.
    public var number: Int
    public var url: URL
    public var title: String
    /// A short excerpt for the hover card.
    public var snippet: String?
    /// The page itself was read for the answer, not only its search snippet.
    /// Optional so older rows decode; nil means no.
    public var wasRead: Bool?
    /// File facts known at search time. Older conversations and web
    /// citations have neither field. No extra text is persisted.
    var fileVersion: FindFileVersion?
    var fileNeedsVerification: Bool?

    public var id: Int { number }

    /// The page itself was read (the sources strip shows it as a card).
    public var isRead: Bool { wasRead ?? false }

    public init(number: Int, url: URL, title: String, snippet: String? = nil, isRead: Bool = false) {
        self.number = number
        self.url = url
        self.title = title
        self.snippet = snippet
        self.wasRead = isRead ? true : nil
    }

    /// The site, without "www." ("reuters.com").
    public var site: String {
        if url.isFileURL { return url.lastPathComponent }
        var host = url.host() ?? url.absoluteString
        if host.hasPrefix("www.") { host.removeFirst(4) }
        return host
    }

    /// The chip label: host plus a short path ("oakline.example/sale"), or
    /// the file name for a file on this Mac (Find).
    public var label: String {
        if url.isFileURL { return url.lastPathComponent }
        var host = url.host() ?? url.absoluteString
        if host.hasPrefix("www.") { host.removeFirst(4) }
        let path = url.path().trimmingCharacters(in: CharacterSet(charactersIn: "/"))
        guard !path.isEmpty else { return host }
        let first = path.split(separator: "/").first.map(String.init) ?? path
        return first.count <= 18 ? "\(host)/\(first)" : host
    }
}

/// One step the assistant took before answering (the steps disclosure).
public struct ChatStep: Sendable, Hashable, Codable {
    public enum Kind: String, Sendable, Hashable, Codable {
        /// A `web_search` call: `query`, `resultCount`.
        case search
        /// An `open_page` call: `url`, `title`.
        case readPage
        /// A tool that failed: `detail` says why.
        case failed
        /// A `search_files` call (Find): `query`, `resultCount`.
        case searchFiles
        /// How long the answer's tool work and writing took: `seconds`.
        /// Never shown as a line of its own.
        case elapsed
    }

    public var kind: Kind
    public var query: String?
    public var resultCount: Int?
    public var url: URL?
    public var title: String?
    public var detail: String?
    /// For `.elapsed`, whole seconds.
    public var seconds: Int?

    public init(kind: Kind, query: String? = nil, resultCount: Int? = nil, url: URL? = nil,
                title: String? = nil, detail: String? = nil, seconds: Int? = nil) {
        self.kind = kind
        self.query = query
        self.resultCount = resultCount
        self.url = url
        self.title = title
        self.detail = detail
        self.seconds = seconds
    }

    public static func elapsed(seconds: Int) -> ChatStep {
        ChatStep(kind: .elapsed, seconds: seconds)
    }

    public static func search(_ query: String, results: Int) -> ChatStep {
        ChatStep(kind: .search, query: query, resultCount: results)
    }

    public static func searchFiles(_ query: String, results: Int) -> ChatStep {
        ChatStep(kind: .searchFiles, query: query, resultCount: results)
    }

    public static func readPage(_ url: URL, title: String?) -> ChatStep {
        ChatStep(kind: .readPage, url: url, title: title)
    }

    /// Every search provider refused this Mac (rate limits, a CAPTCHA).
    public static let webSearchUnavailable = ChatStep(
        kind: .failed, detail: "Web search is temporarily unavailable (the search providers are rate-limiting this Mac)")
}

/// The one-line header of the steps disclosure.
public enum ChatStepsSummary {
    /// Shown in the answer itself (not only in the steps) when every search
    /// was refused and nothing was found or read: the person learns the web
    /// was not checked whatever the model wrote.
    public static let webUnavailableNotice = "Web search was unavailable (the search providers are rate-limiting "
        + "this Mac), so this answer was not checked against the web."

    public static func webUnavailableNotice(steps: [ChatStep]) -> String? {
        guard steps.contains(.webSearchUnavailable) else { return nil }
        let foundSomething = steps.contains { step in
            step.kind == .readPage || (step.kind == .search && (step.resultCount ?? 0) > 0)
        }
        return foundSomething ? nil : webUnavailableNotice
    }

    /// "2 searches · read 3 pages · 1 min 12 s" (board 2, after it
    /// answers); "Searched your files" for Find alone; "Reasoning" when the
    /// model only thought; nil when there is nothing to disclose.
    public static func title(steps: [ChatStep], hasReasoning: Bool) -> String? {
        let searches = steps.filter { $0.kind == .search }.count
        let pages = steps.filter { $0.kind == .readPage }.count
        let fileSearches = steps.filter { $0.kind == .searchFiles }.count
        let time = steps.last { $0.kind == .elapsed }?.seconds.flatMap(duration)
        let work = steps.filter { $0.kind != .elapsed }
        var parts: [String] = []
        let unavailable = steps.contains(.webSearchUnavailable)
        if searches > 0 || pages > 0 {
            if searches > 0 { parts.append(searches == 1 ? "1 search" : "\(searches) searches") }
            if pages > 0 { parts.append(pages == 1 ? "read 1 page" : "read \(pages) pages") }
            if unavailable { parts.append("web search unavailable") }
            if fileSearches > 0 { parts.append("your files") }
        } else if fileSearches > 0 {
            parts.append(fileSearches == 1 ? "Searched your files" : "Searched your files · \(fileSearches) searches")
            if unavailable { parts.append("web search unavailable") }
        } else if unavailable {
            parts.append("Web search unavailable")
        } else if !work.isEmpty {
            parts.append("Tried the web")
        } else {
            return hasReasoning ? "Reasoning" : nil
        }
        if let time { parts.append(time) }
        return parts.joined(separator: " · ")
    }

    /// "38 s", "1 min 12 s", "3 min"; nil under a second.
    public static func duration(_ seconds: Int) -> String? {
        guard seconds >= 1 else { return nil }
        guard seconds >= 60 else { return "\(seconds) s" }
        let rest = seconds % 60
        return rest == 0 ? "\(seconds / 60) min" : "\(seconds / 60) min \(rest) s"
    }

    /// The stopped-before-answering card (board 2): "It searched once and
    /// read 2 pages, then you stopped it. Nothing was written yet."
    public static func stoppedDetail(steps: [ChatStep]) -> String {
        let searches = steps.filter { $0.kind == .search }.count
        let pages = steps.filter { $0.kind == .readPage }.count
        let fileSearches = steps.filter { $0.kind == .searchFiles }.count
        var did: [String] = []
        switch searches {
        case 0: break
        case 1: did.append("searched once")
        case 2: did.append("searched twice")
        default: did.append("searched \(searches) times")
        }
        if pages > 0 { did.append(pages == 1 ? "read 1 page" : "read \(pages) pages") }
        if fileSearches > 0 { did.append("searched your files") }
        let what = did.isEmpty ? "It started looking things up" : "It " + did.joined(separator: " and ")
        return "\(what), then you stopped it. Nothing was written yet."
    }

    /// Under the sources strip (board 3): how many results the model saw
    /// only as snippets. Nil when every result was read.
    public static func skimmedNote(steps: [ChatStep]) -> String? {
        let results = steps.filter { $0.kind == .search }.compactMap(\.resultCount).reduce(0, +)
        let pages = steps.filter { $0.kind == .readPage }.count
        let skimmed = results - pages
        guard skimmed > 0 else { return nil }
        return skimmed == 1 ? "1 more result was skimmed from its snippet only"
                            : "\(skimmed) more results were skimmed from their snippets only"
    }

    /// Shown under the queries whenever the web was used.
    public static let privacyNote = "These searches went to search engines through SearXNG on this Mac, and the pages were fetched from this Mac (web search is opt-in). The model and what it read stay here."
}

/// What a finished or stopped assistant message records in `finishRawValue`.
public enum ChatFinish: String, Sendable, Hashable, Codable {
    case stop, length, toolCalls, cancelled, failed

    public init(_ finish: GenerationFinish) {
        switch finish {
        case .stop: self = .stop
        case .length: self = .length
        case .toolCalls: self = .toolCalls
        }
    }
}

enum ChatJSON {
    static let encoder: JSONEncoder = {
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.sortedKeys]
        return encoder
    }()

    static func encode<T: Encodable>(_ value: T) -> Data? {
        try? encoder.encode(value)
    }

    static func decode<T: Decodable>(_ type: T.Type, from data: Data?) -> T? {
        guard let data else { return nil }
        return try? JSONDecoder().decode(type, from: data)
    }
}

extension StoredMessage {
    public var role: ChatTurn.Role { ChatTurn.Role(rawValue: roleRawValue) ?? .user }

    public var toolCalls: [ToolCall] {
        get { ChatJSON.decode([ToolCall].self, from: toolCallsJSON) ?? [] }
        set { toolCallsJSON = newValue.isEmpty ? nil : ChatJSON.encode(newValue) }
    }

    public var citations: [ChatCitation] {
        get { ChatJSON.decode([ChatCitation].self, from: citationsJSON) ?? [] }
        set { citationsJSON = newValue.isEmpty ? nil : ChatJSON.encode(newValue) }
    }

    public var steps: [ChatStep] {
        get { ChatJSON.decode([ChatStep].self, from: stepsJSON) ?? [] }
        set { stepsJSON = newValue.isEmpty ? nil : ChatJSON.encode(newValue) }
    }

    public var finish: ChatFinish? { finishRawValue.flatMap(ChatFinish.init(rawValue:)) }

    public var model: AppModel? { modelRawValue.flatMap(AppModel.init(rawValue:)) }

    /// The turn this message contributes to the model's history.
    public var turn: ChatTurn {
        ChatTurn(role: role, content: content, reasoning: reasoning, toolCalls: toolCalls,
                 toolCallID: toolCallID, toolName: toolName)
    }
}

extension Conversation {
    public var model: AppModel {
        get { AppModel(rawValue: modelRawValue) ?? .gemma4_12b }
        set { modelRawValue = newValue.rawValue }
    }

    /// Messages in order.
    public var orderedMessages: [StoredMessage] {
        messages.sorted { $0.index < $1.index }
    }
}
