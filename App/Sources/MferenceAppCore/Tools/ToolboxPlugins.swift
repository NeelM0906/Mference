import Foundation

/// A plugin over a `ChatToolbox` made per answer: how the Web and Files
/// toolboxes join the registry with the same tool names, schemas and
/// results. Each answer gets a fresh toolbox, so sources number from 1.
public struct ToolboxPlugin: ToolPlugin {
    public let id: String
    public let title: String
    public let symbol: String
    public let tools: [ToolSpec]
    public let chip: ToolChip?
    public let mayShortenResults: Bool
    public var returnsPrivateText: Bool { chip != .web }
    private let make: @MainActor @Sendable (ToolSessionContext) -> (any ChatToolbox)?
    private let present: @Sendable (ToolCall, ToolSpec?) -> ToolPresentation

    public init(id: String, title: String, symbol: String, tools: [ToolSpec], chip: ToolChip?,
                mayShortenResults: Bool = true,
                makeToolbox: @escaping @MainActor @Sendable (ToolSessionContext) -> (any ChatToolbox)?,
                presentation: @escaping @Sendable (ToolCall, ToolSpec?) -> ToolPresentation) {
        self.mayShortenResults = mayShortenResults
        self.id = id
        self.title = title
        self.symbol = symbol
        self.tools = tools
        self.chip = chip
        self.make = makeToolbox
        self.present = presentation
    }

    @MainActor
    public func makeSession(_ context: ToolSessionContext) -> (any ToolSession)? {
        make(context).map(ToolboxSession.init)
    }

    public func presentation(of call: ToolCall) -> ToolPresentation {
        present(call, tools.first { $0.name == call.name })
    }

    /// An empty search, or an address that cannot be read, is answered before
    /// it asks or leaves a row that says it went out.
    public func argumentProblem(_ call: ToolCall) -> String? {
        guard chip == .web else { return nil }
        if call.name == "web_search", let query = call.arguments[string: "query"],
           WebQuery.sent(for: query, now: .now) == nil { return "\"query\" is empty." }
        if call.name == "open_page", let address = call.arguments[string: "url"],
           WebToolbox.pageURL(address) == nil {
            return "\"url\" must be the address of a search result or of a link the person wrote."
        }
        return nil
    }

    public func outbound(for call: ToolCall) -> OutboundContent? {
        guard chip == .web else { return nil }
        // By the tool's name: a stray argument passes the schema, and must
        // not stand in for the one the tool uses.
        if call.name == "web_search", let query = call.arguments[string: "query"] {
            // As it is sent; an empty search never gets here (`argumentProblem`).
            // The year is not the model's, and joined on it would turn a
            // private number at the end into another number.
            let sent = WebQuery.sent(for: query, now: .now)
            return OutboundContent(destination: "Web search", fields: [OutboundField("Search", sent?.words ?? "")]
                + (sent?.year.map { [OutboundField("Year, added by Mference", $0)] } ?? []))
        }
        guard call.name == "open_page", let address = call.arguments[string: "url"] else {
            return OutboundContent(destination: "Web", fields: [OutboundField(call.name, call.arguments.canonicalText)])
        }
        // Read as a person would: "%20" and "+" can hide words.
        let shown = address.replacingOccurrences(of: "+", with: " ").removingPercentEncoding ?? address
        return OutboundContent(destination: WebToolbox.pageURL(address)?.host(percentEncoded: false) ?? "A page",
                               fields: [OutboundField("Page", shown)])
    }
}

/// Runs a toolbox's calls as a session.
struct ToolboxSession: ToolSession {
    let toolbox: any ChatToolbox

    func systemPrompt(now: Date) -> String? { toolbox.systemPrompt(now: now) }

    func run(_ call: ToolCall, context: ToolRunContext) async -> ToolOutcome {
        await toolbox.run(call, progress: context.progress)
    }
}

extension ToolboxPlugin {
    /// Web: `web_search` and `open_page` from the versioned web-answers
    /// spec. Both leave the Mac, so they need the chat's Web chip.
    /// `makeToolbox` returns nil while web search cannot run.
    public static func web(spec: WebAnswersSpec,
                           makeToolbox: @escaping @MainActor @Sendable (ToolSessionContext) -> (any ChatToolbox)?)
        -> ToolboxPlugin {
        let titles = ["web_search": "Search the web", "open_page": "Open a page"]
        let tools = spec.tools.map { definition in
            ToolSpec(definition: definition, effect: .leavesMac, title: titles[definition.name] ?? definition.name)
        }
        // Web text is fenced per block and bounded by the toolbox's own limits.
        return ToolboxPlugin(id: "web", title: "Web", symbol: "globe", tools: tools, chip: .web,
                             mayShortenResults: false, makeToolbox: makeToolbox, presentation: webPresentation)
    }

    /// Files: `search_files` over Find's index. It reads, and needs the
    /// chat's Files chip; `makeToolbox` returns nil while Find is off.
    public static func files(makeToolbox: @escaping @MainActor @Sendable (ToolSessionContext) -> (any ChatToolbox)?)
        -> ToolboxPlugin {
        let tools = FilesToolbox.toolDefinitions.map { definition in
            ToolSpec(definition: definition, effect: .reads,
                     title: definition.name == "search_files" ? "Search your files" : definition.name,
                     note: definition.name == "search_files" ? "folders chosen in Find" : nil)
        }
        return ToolboxPlugin(id: "files", title: "Files", symbol: "folder", tools: tools, chip: .files,
                             mayShortenResults: false, makeToolbox: makeToolbox, presentation: filesPresentation)
    }

    static func webPresentation(_ call: ToolCall, _ spec: ToolSpec?) -> ToolPresentation {
        switch call.name {
        case "web_search":
            return ToolPresentation(title: "Search the web", summary: call.arguments[string: "query"] ?? "",
                                    kind: .web)
        case "open_page":
            let string = call.arguments[string: "url"] ?? ""
            let host = URL(string: string)?.host(percentEncoded: false) ?? string
            return ToolPresentation(title: "Open a page", summary: host, kind: .web)
        default:
            return ToolPresentation(title: spec?.title ?? call.name,
                                    summary: ToolPresentation.argumentSummary(call.arguments), kind: .web)
        }
    }

    static func filesPresentation(_ call: ToolCall, _ spec: ToolSpec?) -> ToolPresentation {
        ToolPresentation(title: spec?.title ?? call.name, summary: FilesToolbox.searchQuery(for: call)?.text ?? "",
                         kind: .file)
    }
}

/// The other direction: one answer's registry tools behind the
/// `ChatToolbox` contract, every call going through the pipeline. Lets the
/// current answer loop use the registry until the chat runner calls the
/// pipeline itself (team R). The model reads the shortened text.
public final class PipelineToolbox: ChatToolbox {
    public let answer: ToolAnswer
    public let pipeline: ToolPipeline

    public init(answer: ToolAnswer, pipeline: ToolPipeline) {
        self.answer = answer
        self.pipeline = pipeline
    }

    public func systemPrompt(now: Date) -> String? { answer.systemPrompt(now: now) }

    public var definitions: [ToolDefinition] { answer.definitions }

    public func run(_ call: ToolCall) async -> ToolOutcome {
        await run(call, progress: { _ in })
    }

    public func run(_ call: ToolCall, progress: @escaping @Sendable (ToolProgress) -> Void) async -> ToolOutcome {
        await pipeline.run(call, in: answer, progress: progress).outcome
    }
}
