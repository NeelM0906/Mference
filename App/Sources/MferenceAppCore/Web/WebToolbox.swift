import Foundation
import Synchronization

/// The versioned prompt and tool schemas for web answers
/// (`Web/Resources/web-answers.v<N>.json`, spec 4.5.3). From v3 the web
/// prompt follows `ChatSystemPrompt` (who the assistant is, the date, the
/// reply language) in the same system turn; an evaluation that reproduces
/// what the app sends needs both.
public struct WebAnswersSpec: Sendable {
    /// What the chat loads: the chat runner keeps earlier tool results and
    /// numbers sources once per chat (`ToolAnswer`, through the tool
    /// pipeline), as v6 says. v5 (each answer's sources from 1, earlier
    /// results dropped) stays for evaluations.
    public static let currentVersion = chatWideVersion
    /// The prompt for chats that keep earlier tool results and number their
    /// sources once per chat.
    public static let chatWideVersion = 6

    public let version: Int
    public let systemPromptTemplate: String
    public let tools: [ToolDefinition]

    /// This target's SwiftPM resource bundle. The generated `Bundle.module`
    /// accessor searches `Bundle.main.bundleURL` — the root of a packaged
    /// .app, where code signing forbids content — and then a build-directory
    /// path that does not exist on a clean machine, so check the app's
    /// Contents/Resources explicitly first.
    private static var resourceBundle: Bundle {
        if let resources = Bundle.main.resourceURL {
            let packaged = resources.appendingPathComponent("MferenceApp_MferenceAppCore.bundle")
            if FileManager.default.fileExists(atPath: packaged.path), let bundle = Bundle(url: packaged) {
                return bundle
            }
        }
        return .module
    }

    public static func load(version: Int = currentVersion) throws -> WebAnswersSpec {
        guard let url = resourceBundle.url(forResource: "web-answers.v\(version)", withExtension: "json") else {
            throw CocoaError(.fileNoSuchFile)
        }
        return try parse(Data(contentsOf: url))
    }

    public static func parse(_ data: Data) throws -> WebAnswersSpec {
        guard let root = try JSONSerialization.jsonObject(with: data) as? [String: Any],
              let version = root["version"] as? Int,
              let prompt = root["systemPrompt"] as? String,
              let tools = root["tools"] as? [[String: Any]] else {
            throw CocoaError(.fileReadCorruptFile)
        }
        let definitions = try tools.map { tool -> ToolDefinition in
            guard let name = tool["name"] as? String, let description = tool["description"] as? String,
                  let parameters = tool["parameters"] else { throw CocoaError(.fileReadCorruptFile) }
            return ToolDefinition(name: name, description: description, parameters: ToolJSON(jsonObject: parameters))
        }
        return WebAnswersSpec(version: version, systemPromptTemplate: prompt, tools: definitions)
    }

    public func systemPrompt(now: Date) -> String {
        let date = now.formatted(.dateTime.weekday(.wide).day().month(.wide).year())
        let year = String(Calendar.current.component(.year, from: now))
        return systemPromptTemplate.replacingOccurrences(of: "{{date}}", with: date)
            .replacingOccurrences(of: "{{year}}", with: year)
    }
}

extension ToolJSON {
    /// From a `JSONSerialization` object.
    public init(jsonObject value: Any) {
        switch value {
        case let dictionary as [String: Any]: self = .object(dictionary.mapValues(ToolJSON.init(jsonObject:)))
        case let array as [Any]: self = .array(array.map(ToolJSON.init(jsonObject:)))
        case let string as String: self = .string(string)
        case let number as NSNumber:
            if CFGetTypeID(number) == CFBooleanGetTypeID() { self = .bool(number.boolValue) }
            else if CFNumberIsFloatType(number) { self = .number(number.doubleValue) }
            else { self = .integer(number.int64Value) }
        default: self = .null
        }
    }

    /// The string value of `key` in an object.
    public subscript(string key: String) -> String? {
        guard case .object(let object) = self, case .string(let value)? = object[key] else { return nil }
        return value
    }
}

/// Runs `web_search` and `open_page` for one answer. Sources get numbers in
/// the order they first appear, so "[2]" means the same page all answer long.
///
/// From prompt v4 a search also reads the best few results itself, in
/// parallel and within `readDeadline`, and hands the model excerpts around
/// the question (review #3): a small model rarely chose to open a page.
/// v5 adds follow-ups (earlier pages are gone, so search again), lists from a
/// page, and a one-sentence lead for every answer.
public final class WebToolbox: ChatToolbox {
    public let spec: WebAnswersSpec
    private let searchBase: (@Sendable () async throws -> URL)?
    /// Re-read before every tool call: Settings or offline mode may have
    /// turned web search off while this answer was being written.
    private let isAllowed: (@Sendable () async -> Bool)?
    private let http: WebHTTP
    private let client: SearXNGClient
    private let reader: PageReader
    private let now: @Sendable () -> Date
    private let readDeadline: Duration
    private let state = Mutex(State())
    /// Pages read per answer, by the app after a search and by `open_page`.
    public static let maxPages = 6
    /// Pages the app reads itself after each search.
    public static let autoReadPages = 3
    /// Results tried per search to read `autoReadPages` (some fail).
    public static let maxReadAttempts = 6
    /// Characters of each page read after a search (an excerpt around the
    /// question when the page is longer).
    public static let excerptCharacters = 2_500
    /// Characters of a page read with `open_page`.
    public static let openPageCharacters = 6_000
    /// Longest query sent to SearXNG.
    public static let maxQueryLength = 200
    /// Markers around everything taken from the web (prompt v2: untrusted),
    /// with a random code per tool call so a page cannot guess the closing
    /// marker. Web text inside is also neutralized (no "<<<" or ">>>").
    static func markers() -> (start: String, end: String) {
        let code = (0..<4).map { _ in String(format: "%02x", UInt8.random(in: .min ... .max)) }.joined()
        return ("<<<WEB CONTENT \(code)>>>", "<<<END WEB CONTENT \(code)>>>")
    }

    private struct State {
        var numbers: [String: Int] = [:]
        var citations: [Int: ChatCitation] = [:]
        var pagesRead = 0
        /// Pages already read in this answer (allowlist keys).
        var readKeys: Set<String> = []
        /// Searches already made (normalized), so a repeat is not sent.
        var queries: Set<String> = []
        /// The words of the latest search, for `open_page` excerpts.
        var focus: [String] = []
        /// The search providers refused this Mac: no more searches this answer.
        var blocked = false
        /// Searches that found nothing, and whether any found something.
        var emptySearches = 0
        var foundResults = false
        /// An empty search came back with every web engine failing.
        var providersFailed = false
    }

    /// The tools withdrawn when web search cannot help any more: both when
    /// nothing was found, only the search when there are results to open.
    static let webTools: Set<String> = ["web_search", "open_page"]
    static let searchTool: Set<String> = ["web_search"]
    /// Searches that may all come back empty before searching stops.
    public static let maxEmptySearches = 2
    /// The base prompt gives today's date; a blocked answer still opened
    /// with it (round 16).
    static let noDate = "Do not state today's date or the current year unless asked."
    /// Other tools (Files) may still be offered beside the web.
    static let answerWithoutWeb = "Answer without the web (use your other tools if you have any, and what you "
        + "know), and say plainly that the web could not be checked. " + noDate
    static let answerWithNothingFound = "Answer without the web (use your other tools if you have any, and what "
        + "you know), and say that the web had nothing on it. " + noDate
    static let unavailableNote = "Web search is temporarily unavailable: the search providers are refusing "
        + "requests from this Mac for now (rate limits). Searching again will not help. " + answerWithoutWeb
    /// After earlier searches found results: the answer comes from those.
    static let unavailableAfterResultsNote = "Web search is now unavailable: the search providers are refusing "
        + "requests from this Mac for now (rate limits). Do not search again. Answer from the results and pages "
        + "above, and say plainly what the web could not be checked for. " + noDate

    /// `searchBase` returns the running SearXNG's base URL (starting it if
    /// needed); nil when this build has no SearXNG, and the tools say so.
    public init(spec: WebAnswersSpec, http: WebHTTP, searchBase: (@Sendable () async throws -> URL)?,
                isAllowed: (@Sendable () async -> Bool)? = nil, now: @escaping @Sendable () -> Date = { .now },
                readDeadline: Duration = .seconds(15)) {
        self.isAllowed = isAllowed
        self.spec = spec
        self.searchBase = searchBase
        self.http = http
        self.client = SearXNGClient(http: http)
        self.reader = PageReader(http: http, maxCharacters: Self.openPageCharacters)
        self.now = now
        self.readDeadline = readDeadline
    }

    public func systemPrompt(now: Date) -> String? { spec.systemPrompt(now: now) }

    public var definitions: [ToolDefinition] { spec.tools }

    /// A link the person wrote in this chat opens with `open_page` like a
    /// search result. Only web pages pass (`WebAllowlist.key`), and every
    /// fetch still checks the host's addresses and the size and redirect
    /// limits. A link written without its scheme ("github.com/x") may be
    /// opened over https as well as http.
    public func allowPages(writtenBy texts: [String]) {
        for url in Self.links(in: texts) { http.allowlist.allowPage(url) }
    }

    /// The URL `open_page` was given. One without a scheme, as the person
    /// typed it ("github.com/x"), is tried over https; the allowlist still
    /// decides whether it opens.
    static func pageURL(_ string: String) -> URL? {
        let trimmed = string.trimmingCharacters(in: .whitespacesAndNewlines)
        guard let url = URL(string: trimmed) else { return nil }
        guard url.scheme == nil else { return url }
        let bare = trimmed.hasPrefix("//") ? String(trimmed.dropFirst(2)) : trimmed
        return URL(string: "https://" + bare) ?? url
    }

    static func links(in texts: [String]) -> [URL] {
        guard let detector = try? NSDataDetector(types: NSTextCheckingResult.CheckingType.link.rawValue) else {
            return []
        }
        var urls: [URL] = []
        for text in texts {
            let range = NSRange(text.startIndex..., in: text)
            for match in detector.matches(in: text, range: range) {
                guard let detected = match.url, let written = Range(match.range, in: text),
                      var components = URLComponents(url: detected, resolvingAgainstBaseURL: false) else { continue }
                // "…/Mference?" ends a question, not an empty query.
                if components.query?.isEmpty == true { components.query = nil }
                guard let url = components.url else { continue }
                urls.append(url)
                let hasScheme = text[written].range(of: "://") != nil
                if !hasScheme, url.scheme?.lowercased() == "http" {
                    components.scheme = "https"
                    if let secure = components.url { urls.append(secure) }
                }
            }
        }
        return urls
    }

    public func run(_ call: ToolCall) async -> ToolOutcome {
        await run(call, progress: { _ in })
    }

    public func run(_ call: ToolCall, progress: @escaping @Sendable (ToolProgress) -> Void) async -> ToolOutcome {
        if let isAllowed, !(await isAllowed()) {
            return failure("Web search was turned off (Settings or offline mode); answer without the web.")
        }
        switch call.name {
        case "web_search":
            guard let raw = call.arguments[string: "query"]?.trimmingCharacters(in: .whitespacesAndNewlines),
                  !raw.isEmpty else {
                return failure("web_search needs a non-empty \"query\".")
            }
            let query = String(raw.split(whereSeparator: \.isNewline).joined(separator: " ").prefix(Self.maxQueryLength))
            return await search(WebQuery.withCurrentYear(query, now: now()), progress: progress)
        case "open_page":
            guard let string = call.arguments[string: "url"], let url = Self.pageURL(string) else {
                return failure("open_page needs the \"url\" of a search result or of a link the person wrote.")
            }
            return await open(url, progress: progress)
        default:
            return failure("There is no tool named \(call.name).")
        }
    }

    // MARK: Tools

    private func search(_ query: String, progress: @escaping @Sendable (ToolProgress) -> Void) async -> ToolOutcome {
        guard let searchBase else {
            return failure(WebError.searchUnavailable("it is not included in this build of Mference.").message)
        }
        enum Refusal { case blocked, blockedAfterResults, nothingFound, providersFailed }
        let refusal = state.withLock { state -> Refusal? in
            if state.blocked { return state.foundResults ? .blockedAfterResults : .blocked }
            if !state.foundResults, state.emptySearches >= Self.maxEmptySearches {
                return state.providersFailed ? .providersFailed : .nothingFound
            }
            return nil
        }
        // No request: the answer is to be written without the web now.
        switch refusal {
        case .blocked:
            return ToolOutcome(content: "Web search is still unavailable; do not search again. " + Self.answerWithoutWeb,
                               withdrawnTools: Self.webTools)
        case .blockedAfterResults:
            return ToolOutcome(content: "Web search is still unavailable; do not search again. Answer from the "
                + "results and pages above, and say plainly what the web could not be checked for. " + Self.noDate,
                withdrawnTools: Self.searchTool)
        case .nothingFound:
            return ToolOutcome(content: "Searches are finding nothing; do not search again. "
                + Self.answerWithNothingFound, withdrawnTools: Self.webTools)
        case .providersFailed:
            return ToolOutcome(content: "Searches are coming back empty because the search providers did not "
                + "answer; do not search again. " + Self.answerWithoutWeb, withdrawnTools: Self.webTools)
        case nil:
            break
        }
        let normalized = query.lowercased().split(whereSeparator: \.isWhitespace).joined(separator: " ")
        let isNew = state.withLock { state -> Bool in
            state.focus = PageExcerpt.terms(from: query)
            return state.queries.insert(normalized).inserted
        }
        guard isNew else {
            return ToolOutcome(content: "You already searched for “\(query)”; its results and pages are above. "
                + "Answer from them, or search for something different.")
        }
        progress(.started(.searching(query)))
        let response: SearXNGResponse
        var blocked = false
        var providersFailed = false
        /// Engines failed and SearXNG's engine list could not be read: the
        /// web may not have been checked.
        var coverageUnknown = false
        do {
            // Starting SearXNG can take a while and ignores cancellation:
            // Answer now and Stop do not wait for it.
            let base = try await WebHTTP.returningOnCancel { try await searchBase() }
            http.allowlist.setSearchBase(base)
            response = try await client.searchResponse(query, base: base)
            // An empty answer with engines failing: blocked if every engine
            // that searches the web refused, not answered if they all failed
            // (SearXNG's engine list, read here; unreadable: the web may not
            // have been checked).
            if response.results.isEmpty, !response.unresponsiveEngines.isEmpty {
                let web = try? await client.webEngines(base: base)
                // Answer now or Stop while the engine list was read.
                try Task.checkCancellation()
                if let web {
                    blocked = response.isBlocked(webEngines: web)
                    providersFailed = response.webEnginesFailed(web)
                } else {
                    coverageUnknown = true
                }
            }
        } catch {
            // Not searched after all: the model may try the same query again.
            _ = state.withLock { $0.queries.remove(normalized) }
            if Task.isCancelled { return ToolOutcome(content: "Stopped before the search returned.") }
            return failure(Self.message(error))
        }
        if blocked {
            let foundResults = state.withLock { state -> Bool in
                state.blocked = true
                return state.foundResults
            }
            progress(.finished(.webSearchUnavailable))
            return foundResults
                ? ToolOutcome(content: Self.unavailableAfterResultsNote, steps: [.webSearchUnavailable],
                              withdrawnTools: Self.searchTool)
                : ToolOutcome(content: Self.unavailableNote, steps: [.webSearchUnavailable],
                              withdrawnTools: Self.webTools)
        }
        let results = response.results
        let searchStep = ChatStep.search(query, results: results.count)
        progress(.finished(searchStep))
        guard !results.isEmpty else {
            let (capped, anyFailed) = state.withLock { state -> (Bool, Bool) in
                state.emptySearches += 1
                if providersFailed || coverageUnknown { state.providersFailed = true }
                return (!state.foundResults && state.emptySearches >= Self.maxEmptySearches, state.providersFailed)
            }
            let empty = providersFailed
                ? "No results for “\(query)”: the search providers did not answer this search."
                : coverageUnknown
                ? "No results for “\(query)”: some search providers did not answer, so the web may not have been checked."
                : "No results for “\(query)”."
            guard capped else { return ToolOutcome(content: empty, steps: [searchStep]) }
            return ToolOutcome(content: empty + " \(Self.maxEmptySearches) searches found nothing"
                + (anyFailed ? ", and the search providers did not answer: do not search again. " + Self.answerWithoutWeb
                    : ": do not search again. " + Self.answerWithNothingFound),
                steps: [searchStep], withdrawnTools: Self.webTools)
        }
        state.withLock { $0.foundResults = true }
        let markers = Self.markers()
        var lines = ["Results for “\(query)”. Search previews only. Check the page text and dates before calling information current.",
                     markers.start]
        var cited: [ChatCitation] = []
        for result in results {
            http.allowlist.allowPage(result.url)
            let citation = register(result.url, title: result.title, snippet: result.content)
            cited.append(citation)
            lines.append("")
            let date = result.publishedDay.map { "search reports published \($0)" } ?? "date unknown"
            let source = result.content == nil ? "link only" : "snippet"
            lines.append("[\(citation.number)] \(Self.neutralize(Self.withoutFootnotes(result.title))) (\(source), \(date))")
            lines.append(Self.neutralize(result.url.absoluteString))
            if let snippet = result.content {
                lines.append(Self.neutralize(Self.withoutFootnotes(String(snippet.prefix(300)))))
            }
        }
        lines.append(markers.end)
        var content = lines.joined(separator: "\n")
        var steps = [searchStep]

        let read = await readTopPages(of: results, progress: progress)
        if read.isEmpty {
            if let turnedOff = read.turnedOff {
                content += "\n\nWeb search was turned off " + (turnedOff == .beforeReading ? "before" : "while")
                    + " the pages were read; answer from the snippets above."
            } else if Task.isCancelled {
                content += "\n\nStopped before any page was read; answer from the snippets above."
            } else if read.wanted > 0 {
                content += "\n\nNo page could be read. Treat any snippets as unverified and try another source. "
                    + "If the answer cannot be checked, say so."
            }
        } else {
            content += "\n\nThe app read the top results for you. Excerpts from each page, around the question:"
            for (result, page) in read.pages {
                let citation = register(result.url, title: page.title ?? result.title, snippet: result.content,
                                        read: true)
                Self.replace(citation, in: &cited)
                content += "\n\n" + Self.pageBlock(citation: citation, url: result.url, page: page,
                                                   fallbackTitle: result.title)
                steps.append(.readPage(result.url, title: page.title ?? result.title))
            }
            if read.turnedOff != nil {
                content += "\n\nWeb search was turned off while the pages were read; answer from the snippets and "
                    + "excerpts above."
            }
        }
        var result = ToolOutcome(content: content, steps: steps, citations: cited)
        if AnswerEvidence.enabled { result.webReads = read.pages.map { $0.1 } }
        return result
    }

    /// Reads up to `autoReadPages` of the best results in parallel, within
    /// `readDeadline`; a page that fails is replaced by the next result. On
    /// cancellation (Answer now) it returns what it has.
    private func readTopPages(of results: [WebSearchResult], progress: @escaping @Sendable (ToolProgress) -> Void)
        async -> (pages: [(WebSearchResult, ReadablePage)], wanted: Int, isEmpty: Bool, turnedOff: TurnedOff?) {
        let (candidates, terms, wanted) = state.withLock { state in
            let fresh = WebSourceRank.readOrder(results).filter { result in
                !state.readKeys.contains(WebAllowlist.key(result.url) ?? result.url.absoluteString)
            }
            return (Array(fresh.prefix(Self.maxReadAttempts)), state.focus,
                    min(Self.autoReadPages, max(0, Self.maxPages - state.pagesRead)))
        }
        // Nothing to read (all skipped or already read): no "could not be read".
        guard wanted > 0, !candidates.isEmpty else { return ([], 0, true, nil) }
        // Web turned off (Settings or offline mode) since the tool call
        // began: no page is fetched, none is started after it, and a page
        // that arrives after it is not used.
        guard await allowed() else { return ([], wanted, true, .beforeReading) }
        var turnedOff: TurnedOff?
        let reader = self.reader
        let deadline = readDeadline
        var pages: [Int: ReadablePage] = [:]
        await withTaskGroup(of: (Int, ReadablePage?).self) { group in
            var next = 0
            var reading: [Int] = []
            func start() {
                let index = next
                next += 1
                reading.append(index)
                let url = candidates[index].url
                group.addTask {
                    (index, try? await reader.read(url, focus: terms, limit: Self.excerptCharacters))
                }
            }
            // The deadline is a child too: its result ends the wait.
            group.addTask {
                try? await Task.sleep(for: deadline)
                return (-1, nil)
            }
            while next < candidates.count, reading.count < wanted { start() }
            progress(.started(.reading(reading.map { candidates[$0].url })))
            for await (index, page) in group {
                if index < 0 { break }
                reading.removeAll { $0 == index }
                if let page {
                    guard await allowed() else {
                        turnedOff = .whileReading
                        break
                    }
                    pages[index] = page
                    progress(.finished(.readPage(candidates[index].url, title: page.title ?? candidates[index].title)))
                    if pages.count >= wanted { break }
                } else if !Task.isCancelled, next < candidates.count {
                    guard await allowed() else {
                        turnedOff = .whileReading
                        break
                    }
                    // Answer now during the check.
                    if !Task.isCancelled { start() }
                }
                if reading.isEmpty { break }
                progress(.started(.reading(reading.map { candidates[$0].url })))
            }
            group.cancelAll()
        }
        let ordered = pages.keys.sorted().map { (candidates[$0], pages[$0]!) }
        state.withLock { state in
            state.pagesRead += ordered.count
            for (result, _) in ordered { state.readKeys.insert(WebAllowlist.key(result.url) ?? result.url.absoluteString) }
        }
        return (ordered, wanted, ordered.isEmpty, turnedOff)
    }

    /// When Web was found turned off during a search's automatic reads.
    enum TurnedOff { case beforeReading, whileReading }

    /// The live Web setting (nil `isAllowed`: always on).
    private func allowed() async -> Bool {
        guard let isAllowed else { return true }
        return await isAllowed()
    }

    private func open(_ url: URL, progress: @escaping @Sendable (ToolProgress) -> Void) async -> ToolOutcome {
        guard http.allowlist.isAllowedPage(url) else { return failure(WebError.notAllowed(url).message) }
        let key = WebAllowlist.key(url) ?? url.absoluteString
        enum Admission { case alreadyRead, overLimit, allowed([String]) }
        let admission = state.withLock { state -> Admission in
            if state.readKeys.contains(key) { return .alreadyRead }
            guard state.pagesRead < Self.maxPages else { return .overLimit }
            state.pagesRead += 1
            state.readKeys.insert(key)
            return .allowed(state.focus)
        }
        let terms: [String]
        switch admission {
        case .alreadyRead:
            // Keep the reference eligible for chat renumbering without
            // reporting another read or retaining another excerpt.
            let cached = state.withLock { state -> ChatCitation? in
                guard let number = state.numbers[key] else { return nil }
                return state.citations[number]
            }
            guard let source = cached, source.isRead else {
                return ToolOutcome(content: "This page is already being read for this answer.")
            }
            let reference = ChatCitation(number: source.number, url: source.url, title: source.title)
            return ToolOutcome(content: "Page [\(source.number)] was already read above for this "
                + "answer; use that text.", citations: [reference])
        case .overLimit:
            return failure("Already read \(Self.maxPages) pages for this answer. Answer with what you have.")
        case .allowed(let focus):
            terms = focus
        }
        progress(.started(.reading([url])))
        do {
            let page = try await reader.read(url, focus: terms, limit: Self.openPageCharacters)
            let citation = register(url, title: page.title, snippet: nil, read: true)
            let step = ChatStep.readPage(url, title: page.title)
            progress(.finished(step))
            let block = Self.pageBlock(citation: citation, url: url, page: page, fallbackTitle: citation.title)
            var result = ToolOutcome(content: block, steps: [step], citations: [citation])
            if AnswerEvidence.enabled { result.webReads = [page] }
            return result
        } catch {
            state.withLock { state in
                state.pagesRead -= 1
                state.readKeys.remove(key)
            }
            if Task.isCancelled { return ToolOutcome(content: "Stopped before the page was read.") }
            return failure(Self.message(error))
        }
    }

    /// One page in its own untrusted block.
    static func pageBlock(citation: ChatCitation, url: URL, page: ReadablePage, fallbackTitle: String) -> String {
        let markers = markers()
        let label = page.isTruncated ? "Page [\(citation.number)] (excerpt)" : "Page [\(citation.number)]"
        // The URL came from a search result: inside the block, like the results.
        return "\(label):\n\(markers.start)\n\(neutralize(String(url.absoluteString.prefix(500))))\n"
            + "\(neutralize(withoutFootnotes(page.title ?? fallbackTitle)))\n\n\(neutralize(withoutFootnotes(page.text)))\n\(markers.end)"
    }

    static func replace(_ citation: ChatCitation, in citations: inout [ChatCitation]) {
        if let index = citations.firstIndex(where: { $0.number == citation.number }) {
            citations[index] = citation
        } else {
            citations.append(citation)
        }
    }

    // MARK: Helpers

    private func register(_ url: URL, title: String?, snippet: String?, read: Bool = false) -> ChatCitation {
        let key = WebAllowlist.key(url) ?? url.absoluteString
        return state.withLock { state in
            if let number = state.numbers[key], var citation = state.citations[number] {
                if citation.snippet == nil { citation.snippet = snippet }
                if let title, !title.isEmpty, citation.title == citation.url.host() { citation.title = title }
                if read { citation.wasRead = true }
                state.citations[number] = citation
                return citation
            }
            let number = state.numbers.count + 1
            state.numbers[key] = number
            let citation = ChatCitation(number: number, url: url, title: title ?? url.host() ?? url.absoluteString,
                                        snippet: snippet, isRead: read)
            state.citations[number] = citation
            return citation
        }
    }

    /// A page's own footnote markers ("[2]") removed, so they are not read as
    /// the app's source numbers (or renumbered as if they were).
    static func withoutFootnotes(_ text: String) -> String {
        text.replacing(/\[\d{1,4}\]/, with: "")
    }

    /// Page text cannot close the untrusted-content block early.
    public static func neutralize(_ text: String) -> String {
        ToolEvidenceText.external(text)
    }

    private func failure(_ message: String) -> ToolOutcome {
        ToolOutcome(content: message, steps: [ChatStep(kind: .failed, detail: message)])
    }

    static func message(_ error: any Error) -> String {
        if let error = error as? WebError { return error.message }
        if error is CancellationError { return "Stopped." }
        return "The web request failed: \(error.localizedDescription)"
    }
}

/// Gives the chat its web tools and runs SearXNG only while web search is on.
/// One per app; `shutdown()` on quit.
///
/// The master switch is `AppSettings.webSearchEnabled` (Settings > Privacy,
/// the person's consent, L7), together with offline mode
/// (`AppSettings.isWebSearchActive`). A chat's own Web toggle works only while
/// that is on; with it off, turning a chat's Web on asks for consent, and
/// agreeing turns the master switch on.
@MainActor
public final class WebAnswers: ChatToolboxProvider {
    /// The pre-AppSettings key, read once and removed (see `migrateLegacyConsent`).
    public static let legacyEnabledKey = "web.searchEnabled"

    public let settings: AppSettings
    public let process: SearXNGProcess?
    private let spec: WebAnswersSpec?
    private let protocolClasses: [AnyClass]?

    /// Lives as long as the app (one `WebAnswers` per app).
    private var terminationObserver: (any NSObjectProtocol)?

    /// `legacyStore` is where an older build kept its own web switch
    /// (`UserDefaults.standard` in the app).
    public init(settings: AppSettings,
                runtime: SearXNGRuntime? = SearXNGRuntime.locate(),
                protocolClasses: [AnyClass]? = nil,
                legacyStore: any SettingsStore = UserDefaults.standard) {
        self.settings = settings
        let process = runtime.map { SearXNGProcess(runtime: $0) }
        self.process = process
        self.spec = try? WebAnswersSpec.load()
        self.protocolClasses = protocolClasses
        Self.migrateLegacyConsent(from: legacyStore, into: settings)
        // Belt and braces for quit: the shell awaits `shutdown()`; if the app
        // terminates without it, SearXNG still gets SIGTERM synchronously.
        // (`NSApplication.willTerminateNotification`, by name: Core does not
        // import AppKit.)
        terminationObserver = NotificationCenter.default.addObserver(
            forName: Notification.Name("NSApplicationWillTerminateNotification"), object: nil, queue: nil) { _ in
            process?.terminateNow()
        }
        followMasterSwitch()
    }

    /// An earlier build stored its own consent under `web.searchEnabled`. If
    /// the person had turned it on, carry that over once; then drop the key.
    static func migrateLegacyConsent(from store: any SettingsStore, into settings: AppSettings) {
        guard let legacy = store.object(forKey: legacyEnabledKey) as? Bool else { return }
        if legacy, !settings.webSearchEnabled { settings.webSearchEnabled = true }
        store.set(nil, forKey: legacyEnabledKey)
    }

    /// Stops SearXNG whenever web search stops being active (switched off in
    /// Settings, or offline mode turned on).
    private func followMasterSwitch() {
        let active = withObservationTracking {
            settings.isWebSearchActive
        } onChange: { [weak self] in
            Task { @MainActor in self?.followMasterSwitch() }
        }
        if !active, let process { Task { await process.stop() } }
    }

    public var needsWebConsent: Bool { !settings.webSearchEnabled }

    /// Offline mode blocks web search whatever the switch says.
    public var webUnavailableReason: String? {
        settings.offlineMode ? "Offline mode is on" : nil
    }

    public func grantWebConsent() {
        settings.webSearchEnabled = true
    }

    public func makeToolbox(webEnabled: Bool) -> (any ChatToolbox)? {
        guard webEnabled, settings.isWebSearchActive, let spec else { return nil }
        let http = WebHTTP(allowlist: WebAllowlist(), protocolClasses: protocolClasses)
        let settings = self.settings
        let isAllowed: @Sendable () async -> Bool = { await MainActor.run { settings.isWebSearchActive } }
        var searchBase: (@Sendable () async throws -> URL)?
        if let process {
            // Allowed by the check above (run() re-reads Settings first), so
            // a stop from an earlier off/offline phase does not block it.
            searchBase = { try await process.ensureRunning(resumingAfterStop: true) }
        }
        return WebToolbox(spec: spec, http: http, searchBase: searchBase, isAllowed: isAllowed)
    }

    public func webUsageChanged(enabled: Bool) {
        guard let process else { return }
        if enabled, settings.isWebSearchActive {
            Task { await process.warmUp() }
        } else if !enabled {
            Task { await process.stop() }
        }
    }

    /// Stops SearXNG; call on quit.
    public func shutdown() async {
        await process?.stop()
    }
}
