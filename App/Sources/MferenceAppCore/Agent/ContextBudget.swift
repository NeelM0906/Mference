import Foundation

/// How much of a model's context window a chat request may use (spec 3.1):
/// the window `W`, the room kept for the answer `O`, and headroom sized for
/// 8K-32K windows. Older messages are summarized once a request reaches
/// `trigger`, keeping the newest `verbatimTail` word for word.
///
/// Token counts are estimates, at about 3.5 characters a token, as
/// `ToolResultBudget` counts (English runs near 4; page excerpts with
/// numbers and markup lower, and the engine's too-large error catches those),
/// until the engine counts with the model's own tokenizer (engine ask E1).
public struct ContextBudget: Sendable, Hashable {
    /// The context the engine runs the model with, in tokens.
    public var window: Int
    /// Room kept for the answer, in tokens.
    public var output: Int
    /// Room kept for what an estimate misses (template tokens, tool
    /// definitions as rendered), in tokens.
    public var headroom: Int

    public init(window: Int, output: Int, headroom: Int) {
        self.window = window
        self.output = output
        self.headroom = headroom
    }

    /// `model`'s budget at the context the engine gives it (`listed`: the
    /// model's own context, 0 when unknown), with room for an answer of
    /// `maximumCompletionTokens`, at most a quarter of the window.
    public init(model: AppModel, listed: Int, textContextCeiling: Int? = nil,
                maximumCompletionTokens: Int = GenerationOptions().maximumCompletionTokens) {
        let window = textContextCeiling ?? ToolResultBudget.contextTokens(for: model, listed: listed)
        self.init(window: window, output: min(maximumCompletionTokens, window / 4),
                  headroom: max(256, window / 16))
    }

    /// Requests at or above this many tokens summarize older messages
    /// first: `floor(min(W x 0.8, W - O - headroom))`.
    public var trigger: Int { max(0, min(window * 4 / 5, window - output - headroom)) }

    /// The newest messages kept word for word when older ones are
    /// summarized: about 16% of what the prompt may hold.
    public var verbatimTail: Int { max(0, window - output) * 16 / 100 }

    /// One tool result longer than this is cut to its head and tail in the
    /// request (its full text stays in the chat): a quarter of what the
    /// prompt may hold.
    public var toolResultTokens: Int { max(0, window - output) / 4 }

    /// What a request may hold at most, in characters.
    public var characters: Int { max(4_000, Self.characters(tokens: window - output)) }

    // MARK: Estimates

    public static func characters(tokens: Int) -> Int { max(0, tokens) * 7 / 2 }

    public static func tokens(characters: Int) -> Int { (max(0, characters) * 2 + 6) / 7 }

    /// The estimated tokens of a request: its turns' text and calls, and the
    /// tool definitions the template renders.
    public static func tokens(_ turns: [ChatTurn], tools: [ToolDefinition]) -> Int {
        tokens(characters: characters(turns) + characters(tools))
    }

    static func characters(_ turns: [ChatTurn]) -> Int {
        turns.reduce(0) { total, turn in
            let text = (turn.content?.count ?? 0) + (turn.reasoning?.count ?? 0)
            let calls = turn.toolCalls.reduce(0) { $0 + $1.name.count + $1.argumentsJSON.count }
            return total + text + calls
        }
    }

    static func characters(_ tools: [ToolDefinition]) -> Int {
        tools.reduce(0) { $0 + $1.name.count + $1.description.count + $1.parameters.characterCount }
    }
}

extension ToolJSON {
    /// About as many characters as the value written as JSON.
    var characterCount: Int {
        switch self {
        case .null: 4
        case .bool(let value): value ? 4 : 5
        case .integer(let value): String(value).count
        case .number(let value): String(value).count
        case .string(let value): value.count + 2
        case .array(let values): values.reduce(2) { $0 + $1.characterCount + 1 }
        case .object(let fields): fields.reduce(2) { $0 + $1.key.count + 4 + $1.value.characterCount }
        }
    }
}
