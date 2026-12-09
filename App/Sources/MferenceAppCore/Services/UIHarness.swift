#if DEBUG
import Foundation
import Synchronization

// The UI harness (debug builds only): the real Mac app UI over fake services,
// so its screens can be driven by hand or with computer use without loading a
// model or touching the network. App/docs/UI_HARNESS.md describes the fixture
// files; `AppServices.uiHarness(fixture:)` builds the services from them.

public enum UIHarness {
    /// Set to a fixture directory to launch a debug build on the harness.
    public static let environmentVariable = "MFERENCE_UI_HARNESS"

    /// The harness app's bundle ID (`Scripts/ui-harness.sh`), one for every
    /// checkout so computer use needs one grant. That bundle never runs on
    /// the real services: launched without the variable, it stops.
    public static let bundleIdentifier = "ai.mference.app.uiharness"

    /// Names the defaults suite the harness keeps its own preferences in
    /// (the shell's appearance and first run, `@AppStorage`), one per
    /// checkout: the bundle's own domain is shared by every checkout's
    /// harness, and cfprefsd keeps it in the real ~/Library/Preferences
    /// whatever the harness home is.
    public static let defaultsSuiteVariable = "MFERENCE_UI_HARNESS_DEFAULTS"

    /// Used when `defaultsSuiteVariable` is unset or not a harness suite.
    public static let fallbackDefaultsSuite = bundleIdentifier + ".default"

    /// The harness's preferences suite name: the one `environment` names when
    /// it is a harness suite (`bundleIdentifier` + "."), else the fallback.
    /// Never the bundle's own domain.
    public static func defaultsSuiteName(environment: [String: String]) -> String {
        guard let name = environment[defaultsSuiteVariable]?.trimmingCharacters(in: .whitespacesAndNewlines),
              name.hasPrefix(bundleIdentifier + "."), name.count > bundleIdentifier.count + 1 else {
            return fallbackDefaultsSuite
        }
        return name
    }

    /// The harness's preferences (`defaultsSuiteName(environment:)`).
    public static func defaults(environment: [String: String]) -> UserDefaults {
        UserDefaults(suiteName: defaultsSuiteName(environment: environment)) ?? UserDefaults()
    }

    /// Whether `bundleIdentifier` is a harness app's.
    public static func isHarnessBundle(_ identifier: String?) -> Bool {
        guard let identifier else { return false }
        return identifier == bundleIdentifier || identifier.hasPrefix(bundleIdentifier + ".")
    }

    /// Stands for a variable that is set but blank: a harness launch whose
    /// fixture cannot load, never a silent live launch.
    static let blankFixture = URL(filePath: "/nonexistent/MFERENCE_UI_HARNESS-is-set-but-empty",
                                  directoryHint: .isDirectory)

    /// The fixture directory `environment` names; nil only when the variable is unset.
    public static func fixtureDirectory(environment: [String: String]) -> URL? {
        guard let raw = environment[environmentVariable] else { return nil }
        let path = raw.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !path.isEmpty else { return blankFixture }
        return URL(filePath: path, directoryHint: .isDirectory).standardizedFileURL
    }

    /// A fixture file that is there but cannot be read: the app stops at
    /// launch with this message rather than run on half a fixture.
    public struct FixtureError: Error, CustomStringConvertible {
        public var file: String
        public var reason: String
        public var description: String { "UI harness fixture \(file): \(reason)" }
    }

    /// Decodes `name` in `directory`; nil when the file is absent.
    static func decode<Value: Decodable>(_ type: Value.Type, _ name: String, in directory: URL) throws -> Value? {
        let url = directory.appending(path: name)
        guard FileManager.default.fileExists(atPath: url.path) else { return nil }
        do {
            return try JSONDecoder().decode(type, from: Data(contentsOf: url))
        } catch {
            throw FixtureError(file: name, reason: describe(error))
        }
    }

    /// Whether `phrase` is in `text` (case- and accent-insensitive) as whole
    /// words: a letter or digit at either end of the phrase must not run on
    /// into the text around it ("pto" is not in "laptop").
    static func containsWords(_ phrase: String, in text: String) -> Bool {
        guard !phrase.isEmpty else { return false }
        func isWord(_ character: Character) -> Bool { character.isLetter || character.isNumber || character == "_" }
        let wordStart = phrase.first.map(isWord) ?? false
        let wordEnd = phrase.last.map(isWord) ?? false
        var searchStart = text.startIndex
        while searchStart < text.endIndex,
              let found = text.range(of: phrase, options: [.caseInsensitive, .diacriticInsensitive],
                                     range: searchStart..<text.endIndex) {
            let startOK = !wordStart || found.lowerBound == text.startIndex
                || !isWord(text[text.index(before: found.lowerBound)])
            let endOK = !wordEnd || found.upperBound == text.endIndex || !isWord(text[found.upperBound])
            if startOK, endOK { return true }
            searchStart = text.index(after: found.lowerBound)
        }
        return false
    }

    static func describe(_ error: any Error) -> String {
        switch error {
        case DecodingError.dataCorrupted(let context),
             DecodingError.keyNotFound(_, let context),
             DecodingError.typeMismatch(_, let context),
             DecodingError.valueNotFound(_, let context):
            let path = context.codingPath.map(\.stringValue).joined(separator: ".")
            return path.isEmpty ? context.debugDescription : "\(path): \(context.debugDescription)"
        default:
            return String(describing: error)
        }
    }
}

// MARK: - Any JSON value

/// A JSON value as written in a fixture (tool-call arguments).
public struct HarnessJSON: Decodable, Sendable, Hashable {
    public var value: ToolJSON

    public init(_ value: ToolJSON) { self.value = value }

    public init(from decoder: any Decoder) throws {
        let container = try decoder.singleValueContainer()
        if container.decodeNil() { value = .null }
        else if let bool = try? container.decode(Bool.self) { value = .bool(bool) }
        else if let integer = try? container.decode(Int64.self) { value = .integer(integer) }
        else if let number = try? container.decode(Double.self) { value = .number(number) }
        else if let string = try? container.decode(String.self) { value = .string(string) }
        else if let array = try? container.decode([HarnessJSON].self) { value = .array(array.map(\.value)) }
        else { value = .object(try container.decode([String: HarnessJSON].self).mapValues(\.value)) }
    }

    /// Compact JSON text with sorted keys, as a model would write the arguments.
    public static func text(_ value: ToolJSON) -> String {
        let data = (try? JSONSerialization.data(withJSONObject: jsonObject(value),
                                                options: [.sortedKeys, .fragmentsAllowed])) ?? Data("{}".utf8)
        return String(decoding: data, as: UTF8.self)
    }

    static func jsonObject(_ value: ToolJSON) -> Any {
        switch value {
        case .null: NSNull()
        case .bool(let bool): bool
        case .integer(let integer): integer
        case .number(let number): number
        case .string(let string): string
        case .array(let array): array.map(jsonObject)
        case .object(let object): object.mapValues(jsonObject)
        }
    }
}

// MARK: - Scripted chat replies (chat.json)

/// The engine's replies, chosen by the last user message (`chat.json`).
public struct UIHarnessScript: Decodable, Sendable {
    /// One generation.
    public struct Round: Decodable, Sendable, Hashable {
        public var reply: String?
        public var thinking: String?
        public var toolCalls: [ScriptedToolCall]
        /// Pause before each streamed chunk; nil uses the script's default.
        public var tokenDelayMs: Int?
        /// Characters per streamed chunk (a "token"); nil uses the default.
        public var chunkCharacters: Int?
        /// Thrown after the reply (if any) streamed.
        public var error: ScriptedError?

        public init(reply: String? = nil, thinking: String? = nil, toolCalls: [ScriptedToolCall] = [],
                    tokenDelayMs: Int? = nil, chunkCharacters: Int? = nil, error: ScriptedError? = nil) {
            self.reply = reply
            self.thinking = thinking
            self.toolCalls = toolCalls
            self.tokenDelayMs = tokenDelayMs
            self.chunkCharacters = chunkCharacters
            self.error = error
        }

        enum CodingKeys: String, CodingKey { case reply, thinking, toolCalls, tokenDelayMs, chunkCharacters, error }

        public init(from decoder: any Decoder) throws {
            let container = try decoder.container(keyedBy: CodingKeys.self)
            reply = try container.decodeIfPresent(String.self, forKey: .reply)
            thinking = try container.decodeIfPresent(String.self, forKey: .thinking)
            toolCalls = try container.decodeIfPresent([ScriptedToolCall].self, forKey: .toolCalls) ?? []
            tokenDelayMs = try container.decodeIfPresent(Int.self, forKey: .tokenDelayMs)
            chunkCharacters = try container.decodeIfPresent(Int.self, forKey: .chunkCharacters)
            error = try container.decodeIfPresent(ScriptedError.self, forKey: .error)
            if reply == nil, thinking == nil, toolCalls.isEmpty, error == nil {
                throw DecodingError.dataCorrupted(.init(
                    codingPath: decoder.codingPath,
                    debugDescription: "a round needs at least one of reply, thinking, toolCalls or error"))
            }
        }
    }

    public struct ScriptedToolCall: Decodable, Sendable, Hashable {
        public var name: String
        public var arguments: ToolJSON

        public init(name: String, arguments: ToolJSON = .object([:])) {
            self.name = name
            self.arguments = arguments
        }

        enum CodingKeys: String, CodingKey { case name, arguments }

        public init(from decoder: any Decoder) throws {
            let container = try decoder.container(keyedBy: CodingKeys.self)
            name = try container.decode(String.self, forKey: .name)
            arguments = try container.decodeIfPresent(HarnessJSON.self, forKey: .arguments)?.value ?? .object([:])
        }
    }

    /// An `EngineServiceError` by case name (`generationFailed`, `busy`, ...).
    public struct ScriptedError: Decodable, Sendable, Hashable {
        public enum Kind: String, Decodable, Sendable, CaseIterable {
            case generationFailed, loadFailed, busy, requestTooLarge, invalidRequest, modelUnloaded,
                 engineUnavailable, shuttingDown
        }

        public var kind: Kind
        public var message: String?

        public init(kind: Kind, message: String? = nil) {
            self.kind = kind
            self.message = message
        }

        public var engineError: EngineServiceError {
            let message = message ?? "Scripted error."
            return switch kind {
            case .generationFailed: .generationFailed(message)
            case .loadFailed: .loadFailed(message)
            case .busy: .busy
            case .requestTooLarge: .requestTooLarge(message)
            case .invalidRequest: .invalidRequest(message)
            case .modelUnloaded: .modelUnloaded
            case .engineUnavailable: .engineUnavailable
            case .shuttingDown: .shuttingDown
            }
        }
    }

    /// Answers a user message containing `match` (case-insensitive; `*`
    /// matches any). `rounds[n]` answers the n-th generation after that
    /// message, so a tool round can be followed by the answer.
    public struct Rule: Decodable, Sendable, Hashable {
        public var match: String
        /// Tools the request must offer for the rule to match (a re-ask with
        /// Web or Files newly on); nil matches whatever is offered.
        public var tools: Set<String>?
        public var rounds: [Round]

        public init(match: String, tools: Set<String>? = nil, rounds: [Round]) {
            self.match = match
            self.tools = tools
            self.rounds = rounds
        }

        enum CodingKeys: String, CodingKey { case match, tools, rounds }

        /// Either `"rounds": [...]` or one round's fields inline.
        public init(from decoder: any Decoder) throws {
            let container = try decoder.container(keyedBy: CodingKeys.self)
            match = try container.decode(String.self, forKey: .match)
            if let tools = try container.decodeIfPresent([String].self, forKey: .tools) {
                guard !tools.isEmpty else {
                    throw DecodingError.dataCorruptedError(forKey: .tools, in: container,
                                                           debugDescription: "tools is empty")
                }
                self.tools = Set(tools)
            }
            if let rounds = try container.decodeIfPresent([Round].self, forKey: .rounds) {
                guard !rounds.isEmpty else {
                    throw DecodingError.dataCorruptedError(forKey: .rounds, in: container,
                                                           debugDescription: "rounds is empty")
                }
                self.rounds = rounds
            } else {
                rounds = [try Round(from: decoder)]
            }
        }

        /// `offered` nil offers every tool.
        func matches(_ message: String, offering offered: Set<String>? = nil) -> Bool {
            if let tools, let offered, !tools.isSubset(of: offered) { return false }
            return match == "*" || UIHarness.containsWords(match, in: message)
        }
    }

    public static let defaultTokenDelayMs = 30
    public static let defaultChunkCharacters = 4
    public static let builtInFallback = Round(
        reply: "This is the UI harness's default reply. Add a rule to chat.json to script this message.")

    /// Delay for rounds that set none.
    public var tokenDelayMs: Int
    public var chunkCharacters: Int
    /// Answers anything no rule matches.
    public var fallback: Round
    public var rules: [Rule]

    public init(rules: [Rule] = [], fallback: Round = builtInFallback,
                tokenDelayMs: Int = defaultTokenDelayMs, chunkCharacters: Int = defaultChunkCharacters) {
        self.rules = rules
        self.fallback = fallback
        self.tokenDelayMs = tokenDelayMs
        self.chunkCharacters = chunkCharacters
    }

    enum CodingKeys: String, CodingKey { case rules, fallback, tokenDelayMs, chunkCharacters }

    public init(from decoder: any Decoder) throws {
        let container = try decoder.container(keyedBy: CodingKeys.self)
        rules = try container.decodeIfPresent([Rule].self, forKey: .rules) ?? []
        fallback = try container.decodeIfPresent(Round.self, forKey: .fallback) ?? Self.builtInFallback
        tokenDelayMs = try container.decodeIfPresent(Int.self, forKey: .tokenDelayMs) ?? Self.defaultTokenDelayMs
        chunkCharacters = try container.decodeIfPresent(Int.self, forKey: .chunkCharacters)
            ?? Self.defaultChunkCharacters
    }

    /// The round that answers `turns`: the first rule matching the last user
    /// message, at the number of assistant turns since it. Rounds calling a
    /// tool the request does not offer are skipped (a model only calls tools
    /// it is given); nil `tools` offers every tool. Past a rule's last round,
    /// the last round repeats unless it calls tools (that would loop); then,
    /// and when nothing matches, `fallback` answers.
    public func round(for turns: [ChatTurn], tools: Set<String>? = nil) -> Round {
        guard let userIndex = turns.lastIndex(where: { $0.role == .user }) else { return fallback }
        let message = turns[userIndex].content ?? ""
        guard let rule = rules.first(where: { $0.matches(message, offering: tools) }) else { return fallback }
        let rounds = rule.rounds.filter { round in
            tools.map { offered in round.toolCalls.allSatisfy { offered.contains($0.name) } } ?? true
        }
        guard let last = rounds.last else { return fallback }
        let index = turns[(userIndex + 1)...].filter { $0.role == .assistant }.count
        if index < rounds.count { return rounds[index] }
        return last.toolCalls.isEmpty ? last : fallback
    }

    /// `round(for:tools:)` as the scripted engine's reply.
    public func reply(for turns: [ChatTurn], tools: Set<String>? = nil) -> ScriptedEngineService.Reply {
        let round = round(for: turns, tools: tools)
        let calls = round.toolCalls.map { call in
            ToolCall(id: "call_" + UUID().uuidString.prefix(8).lowercased(), name: call.name,
                     arguments: call.arguments, argumentsJSON: HarnessJSON.text(call.arguments))
        }
        return ScriptedEngineService.Reply(
            content: round.reply ?? "", reasoning: round.thinking, toolCalls: calls,
            chunk: max(1, round.chunkCharacters ?? chunkCharacters),
            delay: .milliseconds(max(0, round.tokenDelayMs ?? tokenDelayMs)),
            error: round.error?.engineError)
    }
}

// MARK: - Fake web (web.json)

/// Canned web search results and pages (`web.json`). Nothing goes to the
/// network: `web_search` and `open_page` answer from these.
public struct UIHarnessWeb: Decodable, Sendable {
    public struct Search: Decodable, Sendable {
        /// Matches a query containing it (case-insensitive; `*` any).
        public var match: String
        public var results: [Result]
    }

    public struct Result: Decodable, Sendable {
        public var title: String
        public var url: URL
        public var snippet: String?
    }

    public struct Page: Decodable, Sendable {
        public var url: URL
        public var title: String?
        public var text: String
    }

    public var searches: [Search]
    public var pages: [Page]
    /// How long each tool call takes, so the step's progress shows.
    public var delayMs: Int

    public init(searches: [Search] = [], pages: [Page] = [], delayMs: Int = 600) {
        self.searches = searches
        self.pages = pages
        self.delayMs = delayMs
    }

    enum CodingKeys: String, CodingKey { case searches, pages, delayMs }

    public init(from decoder: any Decoder) throws {
        let container = try decoder.container(keyedBy: CodingKeys.self)
        searches = try container.decodeIfPresent([Search].self, forKey: .searches) ?? []
        pages = try container.decodeIfPresent([Page].self, forKey: .pages) ?? []
        delayMs = try container.decodeIfPresent(Int.self, forKey: .delayMs) ?? 600
    }

    func results(for query: String) -> [Result] {
        searches.first { $0.match == "*" || query.range(of: $0.match, options: .caseInsensitive) != nil }?.results ?? []
    }

    func page(_ url: URL) -> Page? {
        pages.first { $0.url.absoluteString == url.absoluteString }
    }
}

/// The chat's web tools over `UIHarnessWeb`: the real tool definitions and
/// system prompt, canned results, the same steps and citations.
public final class UIHarnessWebToolbox: ChatToolbox {
    private let web: UIHarnessWeb
    private let spec: WebAnswersSpec?
    private let numbers = Mutex<[String: Int]>([:])

    public init(web: UIHarnessWeb, spec: WebAnswersSpec? = try? WebAnswersSpec.load()) {
        self.web = web
        self.spec = spec
    }

    public func systemPrompt(now: Date) -> String? { spec?.systemPrompt(now: now) }

    public var definitions: [ToolDefinition] { spec?.tools ?? [] }

    public func run(_ call: ToolCall) async -> ToolOutcome { await run(call, progress: { _ in }) }

    /// Reports each call's progress as the real web tools do, around the
    /// fixture's delay, so the step card shows what runs.
    public func run(_ call: ToolCall, progress: @escaping @Sendable (ToolProgress) -> Void) async -> ToolOutcome {
        switch call.name {
        case "web_search":
            let query = call.arguments[string: "query"] ?? ""
            progress(.started(.searching(query)))
            guard await pause() else { return ToolOutcome(content: "Stopped before the search returned.") }
            let results = web.results(for: query)
            progress(.finished(.search(query, results: results.count)))
            guard !results.isEmpty else {
                return ToolOutcome(content: "No results for “\(query)”.", steps: [.search(query, results: 0)])
            }
            var lines = ["Results for “\(query)”:"]
            var cited: [ChatCitation] = []
            for result in results {
                let citation = ChatCitation(number: number(for: result.url), url: result.url, title: result.title,
                                            snippet: result.snippet)
                cited.append(citation)
                lines += ["", "[\(citation.number)] \(result.title)", result.url.absoluteString]
                if let snippet = result.snippet { lines.append(snippet) }
            }
            return ToolOutcome(content: lines.joined(separator: "\n"),
                               steps: [.search(query, results: results.count)], citations: cited)
        case "open_page":
            let string = call.arguments[string: "url"]
            let url = string.flatMap { URL(string: $0) }
            if let url { progress(.started(.reading([url]))) }
            guard await pause() else { return ToolOutcome(content: "Stopped before the page was read.") }
            guard let string, let url, let page = web.page(url) else {
                let message = "The page could not be opened (not in the UI harness's web.json)."
                return ToolOutcome(content: message, steps: [ChatStep(kind: .failed, detail: message)])
            }
            let citation = ChatCitation(number: number(for: url), url: url, title: page.title ?? url.host() ?? string,
                                        isRead: true)
            progress(.finished(.readPage(url, title: page.title)))
            return ToolOutcome(content: "Page [\(citation.number)]: \(string)\n\(page.title ?? "")\n\n\(page.text)",
                               steps: [.readPage(url, title: page.title)], citations: [citation])
        default:
            try? await Task.sleep(for: .milliseconds(web.delayMs))
            let message = "There is no tool named \(call.name)."
            return ToolOutcome(content: message, steps: [ChatStep(kind: .failed, detail: message)])
        }
    }

    /// The fixture's delay; false when the call was cancelled (Answer now,
    /// Stop), which then returns at once with no step, like the real tools.
    private func pause() async -> Bool {
        do {
            try await Task.sleep(for: .milliseconds(web.delayMs))
            return !Task.isCancelled
        } catch {
            return false
        }
    }

    private func number(for url: URL) -> Int {
        numbers.withLock { numbers in
            if let number = numbers[url.absoluteString] { return number }
            let number = numbers.count + 1
            numbers[url.absoluteString] = number
            return number
        }
    }
}

/// The chat's web provider in the harness: the real consent and offline
/// rules (`AppSettings`), the fake toolbox.
@MainActor
public final class UIHarnessWebAnswers: ChatToolboxProvider {
    public let settings: AppSettings
    public let web: UIHarnessWeb

    public init(settings: AppSettings, web: UIHarnessWeb) {
        self.settings = settings
        self.web = web
    }

    public var needsWebConsent: Bool { !settings.webSearchEnabled }
    public var webUnavailableReason: String? { settings.offlineMode ? "Offline mode is on" : nil }
    public func grantWebConsent() { settings.webSearchEnabled = true }
    public func webUsageChanged(enabled: Bool) {}

    public func makeToolbox(webEnabled: Bool) -> (any ChatToolbox)? {
        guard webEnabled, settings.isWebSearchActive else { return nil }
        return UIHarnessWebToolbox(web: web)
    }
}
#endif
