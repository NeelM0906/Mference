import Foundation
import Testing
@testable import Mference
@testable import MferenceEngine

/// The native MiniCPM5 2B and 1B renders (`MFTokenizer.miniCPMRender`, a
/// hand-port) against the vendors' own `chat_template.jinja` files, committed
/// beside the `transformers` renders in `MiniCPM5Tokenizer/` and
/// `MiniCPM5_1BTokenizer/`, rendered by `LlamaChatTemplate` (the patched Jinja
/// the GGUF models use). The Jinja render is first checked against every
/// committed `transformers` render, then used as the reference for history that
/// carries `reasoning_content`, which the committed fixtures do not cover: once
/// the engine reports MiniCPM reasoning, clients replay it in that field, and
/// both vendor templates read it before they look for an inline `<think>`.
///
/// Tool definitions are compared without their JSON lines: the fixture
/// generator sorts every key (`function` before `type`, `description` before
/// `name`) while `LlamaChatTemplate` passes the OpenAI order, a difference in
/// how the inputs are given, not in the template. Everything else, history
/// tool calls and their arguments included, must match byte for byte.
@Suite("MiniCPM5 reasoning in history")
struct MiniCPM5ReasoningHistoryTests {
    static let variants: [(fixture: String, variant: MFTokenizer.MiniCPMTemplateVariant)] = [
        ("MiniCPM5Tokenizer", .v2B), ("MiniCPM5_1BTokenizer", .v1B),
    ]

    static func fixtureFolder(_ name: String) -> URL {
        var root = URL(fileURLWithPath: #filePath)
        for _ in 0..<3 { root.deleteLastPathComponent() }   // Tests/MferenceEngine/<file> -> repo root
        return root.appendingPathComponent("Tests/Mference/Core/Tokenization/Fixtures/\(name)")
    }

    static func vendorTemplate(_ fixture: String) throws -> LlamaChatTemplate {
        let source = try String(contentsOf: fixtureFolder(fixture).appendingPathComponent("chat_template.jinja"),
                                encoding: .utf8)
        return try LlamaChatTemplate(source: source, bosToken: "<s>", eosToken: "<|im_end|>")
    }

    static func reference(_ fixture: String, _ messages: [MFTokenizer.Message],
                          tools: [MFTokenizer.FunctionDefinition] = [],
                          thinking: MFTokenizer.MiniCPMThinking) throws -> String {
        let template = try vendorTemplate(fixture)
        var kwargs: [String: any Sendable] = [:]
        switch thinking {
        case .enabled: kwargs["enable_thinking"] = true
        case .disabled: kwargs["enable_thinking"] = false
        case .unspecified: break
        }
        return try template.render(messages: messages, tools: tools, keywordArguments: kwargs)
    }

    /// `rendered` without the tool-definition JSON between `<tools>` and
    /// `\n</tools>`.
    static func withoutToolDefinitions(_ rendered: String) -> String {
        guard let open = rendered.range(of: "<tools>"),
              let close = rendered.range(of: "\n</tools>", range: open.upperBound..<rendered.endIndex) else {
            return rendered
        }
        return String(rendered[..<open.upperBound]) + String(rendered[close.lowerBound...])
    }

    static func jsonValue(_ any: Any) throws -> JSONValue {
        let data = try JSONSerialization.data(withJSONObject: any, options: [.fragmentsAllowed])
        return try JSONDecoder().decode(JSONValue.self, from: data)
    }

    /// The committed `transformers` renders, decoded as `MiniCPM5TemplateTests`
    /// decodes them.
    static func committedRenders(_ fixture: String) throws
        -> [(name: String, messages: [MFTokenizer.Message], tools: [MFTokenizer.FunctionDefinition],
             thinking: MFTokenizer.MiniCPMThinking, render: String)] {
        let url = fixtureFolder(fixture).appendingPathComponent("renders.json")
        let root = try #require(try JSONSerialization.jsonObject(with: Data(contentsOf: url)) as? [String: Any])
        let items = try #require(root["renders"] as? [[String: Any]])
        return try items.map { item in
            let messages = try (item["messages"] as! [[String: Any]]).map { m -> MFTokenizer.Message in
                let calls = try ((m["tool_calls"] as? [[String: Any]]) ?? []).map { call in
                    let function = call["function"] as! [String: Any]
                    return MFTokenizer.HistoricalToolCall(id: call["id"] as! String,
                                                          name: function["name"] as! String,
                                                          arguments: try jsonValue(function["arguments"]!))
                }
                return MFTokenizer.Message(role: MFTokenizer.Role(rawValue: m["role"] as! String)!,
                                           content: m["content"] as? String, toolCalls: calls,
                                           toolCallID: m["tool_call_id"] as? String)
            }
            let tools = try ((item["tools"] as? [[String: Any]]) ?? []).map { tool in
                let function = tool["function"] as! [String: Any]
                return MFTokenizer.FunctionDefinition(name: function["name"] as! String,
                                                      description: function["description"] as! String,
                                                      parameters: try jsonValue(function["parameters"]!))
            }
            let thinking: MFTokenizer.MiniCPMThinking = switch item["enable_thinking"] {
            case let flag as Bool: flag ? .enabled : .disabled
            default: .unspecified
            }
            return (item["name"] as! String, messages, tools, thinking, item["render"] as! String)
        }
    }

    @Test("The vendor templates through LlamaChatTemplate reproduce every committed transformers render")
    func referenceMatchesTransformers() throws {
        for (fixture, _) in Self.variants {
            let renders = try Self.committedRenders(fixture)
            #expect(renders.count > 20)
            for render in renders {
                let reference = try Self.reference(fixture, render.messages, tools: render.tools,
                                                   thinking: render.thinking)
                #expect(Self.withoutToolDefinitions(reference) == Self.withoutToolDefinitions(render.render),
                        "\(fixture) \(render.name)")
            }
        }
    }

    static let weather = MFTokenizer.FunctionDefinition(
        name: "get_weather", description: "Get the current weather for a city.",
        parameters: .object(["type": .string("object"),
                             "properties": .object(["city": .object(["type": .string("string")])]),
                             "required": .array([.string("city")])]))

    /// Histories whose assistant turns carry `reasoning_content`, as a client
    /// replays them once the server reports reasoning.
    static let cases: [(name: String, messages: [MFTokenizer.Message], tools: [MFTokenizer.FunctionDefinition])] = [
        ("reasoning before the last query", [
            .init(role: .user, content: "Q1"),
            .init(role: .assistant, content: "A1", reasoningContent: "R1"),
            .init(role: .user, content: "Q2"),
        ], []),
        ("reasoning after the last query, newlines at the edges", [
            .init(role: .system, content: "Be brief."),
            .init(role: .user, content: "Q"),
            .init(role: .assistant, content: "\n\nA", reasoningContent: "\nR\n"),
        ], []),
        ("reasoning with a tool call and its result", [
            .init(role: .user, content: "Weather in Paris?"),
            .init(role: .assistant, content: nil,
                  toolCalls: [.init(id: "c1", name: "get_weather", arguments: .object(["city": .string("Paris")]))],
                  reasoningContent: "Need the weather."),
            .init(role: .tool, content: "{\"temp\": 21}", toolCallID: "c1"),
            .init(role: .assistant, content: "It is 21 degrees.", reasoningContent: "Got it."),
            .init(role: .user, content: "Thanks"),
        ], [weather]),
        ("reasoning in a tool loop after the last query", [
            .init(role: .user, content: "Weather in Paris?"),
            .init(role: .assistant, content: "",
                  toolCalls: [.init(id: "c1", name: "get_weather", arguments: .object(["city": .string("Paris")]))],
                  reasoningContent: "Need the weather."),
            .init(role: .tool, content: "{\"temp\": 21}", toolCallID: "c1"),
        ], [weather]),
        ("an empty reasoning_content leaves an inline think block in content as it is", [
            .init(role: .user, content: "Q"),
            .init(role: .assistant, content: "<think>x</think>y", reasoningContent: ""),
            .init(role: .user, content: "Q2"),
        ], []),
        ("reasoning_content wins over an inline think block", [
            .init(role: .user, content: "Q"),
            .init(role: .assistant, content: "<think>inline</think>answer", reasoningContent: "field"),
        ], []),
    ]

    @Test("History with reasoning_content renders as the vendor templates render it",
          arguments: [MFTokenizer.MiniCPMThinking.enabled, .disabled, .unspecified])
    func reasoningContentMatchesVendor(thinking: MFTokenizer.MiniCPMThinking) async throws {
        let tokenizer = try await MFTokenizer.load(from: Self.fixtureFolder("MiniCPM5Tokenizer"))
        for (fixture, variant) in Self.variants {
            for item in Self.cases {
                let native = try tokenizer.miniCPMRender(messages: item.messages, tools: item.tools,
                                                         thinking: thinking, variant: variant)
                let reference = try Self.reference(fixture, item.messages, tools: item.tools, thinking: thinking)
                #expect(Self.withoutToolDefinitions(native) == Self.withoutToolDefinitions(reference),
                        "\(fixture) \(item.name)")
            }
        }
    }
}
