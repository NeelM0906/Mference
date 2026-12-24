import Foundation

/// A group of tools a chat asks for when it needs them (`find_tools`), so
/// they take no room in the prompt before that.
public struct ToolArea: Sendable, Hashable {
    /// What the model asks for: "browser", or a connection's name.
    public let id: String
    /// What the tools are for, in one short line. The model reads it before
    /// it has seen any of them, so it names what a person would ask for
    /// (the saved skills by name, say).
    public let summary: String

    public init(id: String, summary: String) {
        self.id = Self.line(id)
        self.summary = Self.line(summary)
    }

    /// Text from outside the app stays on its own line.
    private static func line(_ text: String) -> String {
        text.split(whereSeparator: \.isWhitespace).joined(separator: " ")
    }
}

/// The areas a chat has brought in, kept in its `ChatRecord`.
public struct ToolAreasInUse: Sendable, Hashable, Codable {
    /// In the order they joined, which is the order their tools are listed in.
    public private(set) var joined: [String] = []
    /// The same areas, least recently used first: who leaves first when
    /// another needs the room.
    public private(set) var byUse: [String] = []

    public init() {}

    public var isEmpty: Bool { joined.isEmpty }

    /// Notes a use of `area`, which joins if it had not.
    mutating func use(_ area: String) {
        if !joined.contains(area) { joined.append(area) }
        byUse.removeAll { $0 == area }
        byUse.append(area)
    }

    mutating func remove(_ area: String) {
        joined.removeAll { $0 == area }
        byUse.removeAll { $0 == area }
    }
}

/// The areas of one answer: what each could add, which are listed now, and
/// who leaves when there is no room.
struct ToolAreaList: Sendable {
    /// One area this answer could use, without its always-listed tools.
    struct Area: Sendable {
        let area: ToolArea
        var tools: [ToolSpec]
        /// Its plugins' always-listed tools (`ToolPlugin.openingTool`).
        var openingTools: Set<String>
    }

    enum Joining: Sendable, Hashable {
        /// These tools are listed from the next request on; `left` made room.
        case added([ToolSpec], left: [String])
        case alreadyListed([ToolSpec])
        /// They do not fit beside the areas this answer used, or at all.
        case noRoom
    }

    /// What the added tools may take of every request, in estimated tokens.
    static let limit = 2_500

    /// The areas `find_tools` offers, in registration order.
    let available: [Area]
    private(set) var inUse: ToolAreasInUse
    /// The areas listed now, in the order they joined.
    private(set) var listed: [(id: String, tools: [ToolSpec])] = []
    /// Asked for or called in this answer: these never leave it.
    private var usedNow: Set<String> = []

    init(available: [Area], inUse: ToolAreasInUse) {
        self.available = available
        self.inUse = inUse
        // An area with nothing to add now (its plugin is gone, Web is off)
        // keeps its place for when it is back.
        listed = inUse.joined.compactMap { id in
            available.first { $0.area.id == id }.map { (id, $0.tools) }
        }
        _ = makeRoom()
    }

    func isListed(_ id: String) -> Bool { listed.contains { $0.id == id } }

    /// The area `tool` belongs to.
    func area(of tool: String) -> Area? {
        available.first { $0.openingTools.contains(tool) || $0.tools.contains { $0.name == tool } }
    }

    /// Lists `tools` of the area `id`. Changes nothing when they do not fit.
    mutating func join(_ id: String, tools: [ToolSpec]) -> Joining {
        if let current = listed.first(where: { $0.id == id }) {
            use(id)
            return .alreadyListed(current.tools)
        }
        var next = self
        next.listed.append((id, tools))
        // Away until now, it joins again at the end.
        next.inUse.remove(id)
        next.use(id)
        let left = next.makeRoom()
        guard next.fits else { return .noRoom }
        self = next
        return .added(tools, left: left)
    }

    mutating func use(_ id: String) {
        guard isListed(id) else { return }
        usedNow.insert(id)
        inUse.use(id)
    }

    private var fits: Bool {
        ContextBudget.tokens([], tools: listed.flatMap(\.tools).map(\.definition)) <= Self.limit
    }

    /// The least recently used areas leave until the rest fit.
    private mutating func makeRoom() -> [String] {
        var left: [String] = []
        while !fits, let id = inUse.byUse.first(where: { !usedNow.contains($0) && isListed($0) }) {
            listed.removeAll { $0.id == id }
            inUse.remove(id)
            left.append(id)
        }
        return left
    }
}

/// `find_tools`: the built-in tool that brings an area into the chat. Only
/// offered while there is an area this chat could use. It reads the app's
/// own list, so it never asks and nothing leaves the Mac.
struct FindToolsPlugin: ToolPlugin {
    static let toolName = "find_tools"

    var id: String { Self.toolName }
    var title: String { "More tools" }
    var symbol: String { "puzzlepiece.extension" }
    let tools: [ToolSpec]
    var returnsPrivateText: Bool { false }

    init(areas: [ToolArea]) {
        let lines = areas.map { area in
            "\(area.id): \(area.summary)" + (area.summary.last.map { ".!?".contains($0) } == true ? "" : ".")
        }
        tools = [ToolSpec(definition: ToolDefinition(
            name: Self.toolName,
            // The wording of trial T4 (2026-12-23).
            description: "Get more tools for one area. " + lines.joined(separator: " "),
            parameters: .object([
                "type": .string("object"),
                "properties": .object(["area": .object([
                    "type": .string("string"), "enum": .array(areas.map { .string($0.id) }),
                ])]),
                "required": .array([.string("area")]),
                "additionalProperties": .bool(false),
            ])), effect: .reads, title: "Find tools")]
    }

    func makeSession(_ context: ToolSessionContext) -> (any ToolSession)? { Session() }

    struct Session: ToolSession {
        func systemPrompt(now: Date) -> String? { nil }

        func run(_ call: ToolCall, context: ToolRunContext) async -> ToolOutcome {
            await context.bringIn?(call.arguments[string: "area"] ?? "")
                ?? ToolOutcome(content: "No tools can be added here. Answer without them.")
        }
    }

    /// What the model reads about the area it asked for; nil: it has nothing
    /// this chat could use now.
    static func outcome(_ joining: ToolAreaList.Joining?, area: String) -> ToolOutcome {
        func names(_ tools: [ToolSpec]) -> String { tools.map(\.name).joined(separator: ", ") }
        return switch joining {
        case .added(let tools, let left)?:
            ToolOutcome(content: "Added: \(names(tools)). Call them directly."
                + (left.isEmpty ? "" : " To make room, the \(left.joined(separator: " and ")) tools left; "
                    + "\(toolName) brings them back."), madeProgress: true)
        case .alreadyListed(let tools)?:
            ToolOutcome(content: "The \(area) tools are already listed: \(names(tools)). Call them directly.")
        case .noRoom?:
            ToolOutcome(content: "The \(area) tools were not added: there is no room for them beside the tools this "
                + "answer uses. Go on with the tools you have, and say what you could not do.")
        case nil:
            ToolOutcome(content: "The \(area) tools are not available in this chat right now. Answer without them.")
        }
    }

    /// What a call to a tool still waiting in its area gets.
    static func waitingNote(tool: String, area: String) -> String {
        "The tool \(tool) is not listed yet, so it was not run. Call \(toolName) with area \"\(area)\" first, "
            + "then call it."
    }
}
