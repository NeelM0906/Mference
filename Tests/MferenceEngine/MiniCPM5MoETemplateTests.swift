import CryptoKit
import Foundation
import Mference
import Testing
@testable import MferenceEngine

/// MiniCPM5 15B-A2.5B runs through llama.cpp with the vendor's Jinja template,
/// which uses constructs the Qwen GGUF templates do not (`{% set %}` blocks,
/// `tojson(ensure_ascii=False)`, `messages[::-1]`, `.items()`) and MiniCPM's
/// XML tool calls. These render it through `LlamaChatTemplate` without a model.
@Suite("MiniCPM5 15B template")
struct MiniCPM5MoETemplateTests {
    static func template() throws -> LlamaChatTemplate {
        try LlamaChatTemplate(source: MiniCPM5MoETemplateFixture.template, bosToken: "<s>", eosToken: "<|im_end|>")
    }

    static func render(_ messagesJSON: String, tools: String? = nil,
                       effort: QwenReasoningEffort? = nil) throws -> String {
        let template = try template()
        return try template.render(
            messages: try LlamaBackendTests.messages(messagesJSON),
            tools: try tools.map(LlamaBackendTests.tools) ?? [],
            keywordArguments: LlamaChatTemplate.keywordArguments(
                reasoningEffort: effort, preserveThinking: false,
                readsEnableThinking: template.readsEnableThinking))
    }

    @Test func fixtureIsTheVendorTemplate() {
        let digest = SHA256.hash(data: Data(MiniCPM5MoETemplateFixture.template.utf8))
            .map { String(format: "%02x", $0) }.joined()
        #expect(digest == MiniCPM5MoETemplateFixture.sha256)
    }

    /// The template thinks unless `enable_thinking` is false, so the engine's
    /// default (no effort chosen, the switch left unset) opens a think block,
    /// as the native MiniCPM5 dialect does, and `.off` closes it.
    @Test func thinksByDefaultAndClosesThinkingWhenOff() throws {
        #expect(try Self.template().readsEnableThinking)
        let chat = #"[{"role":"system","content":"Be brief."},{"role":"user","content":"hi"}]"#
        #expect(try Self.render(chat) ==
            "<s><|im_start|>system\nBe brief.<|im_end|>\n<|im_start|>user\nhi<|im_end|>\n<|im_start|>assistant\n<think>\n")
        #expect(try Self.render(chat, effort: .off).hasSuffix("<|im_start|>assistant\n<think>\n\n</think>\n\n"))
        #expect(try Self.render(chat, effort: .medium).hasSuffix("<|im_start|>assistant\n<think>\n"))
    }

    /// Tool definitions go into the system turn, a historical call renders as
    /// MiniCPM's XML with sorted parameters (multi-line values in CDATA), and
    /// the tool result comes back as a user turn.
    @Test func rendersToolsCallsAndResults() throws {
        let tools = #"""
        [{"type":"function","function":{"name":"get_weather","description":"Weather for a city",
          "parameters":{"type":"object","properties":{"city":{"type":"string"}},"required":["city"]}}}]
        """#
        let messages = #"""
        [{"role":"user","content":"Weather in Paris?"},
         {"role":"assistant","content":null,"tool_calls":[{"id":"call_1","type":"function",
           "function":{"name":"get_weather","arguments":"{\"days\":2,\"city\":\"Paris\",\"note\":\"a\\nb\"}"}}]},
         {"role":"tool","tool_call_id":"call_1","content":"{\"temp\":12}"}]
        """#
        let rendered = try Self.render(messages, tools: tools)
        #expect(rendered.hasPrefix(
            "<s><|im_start|>system\n# Tools\n\nYou are provided with function signatures within <tools></tools> XML tags:\n<tools>\n{"))
        #expect(rendered.contains("get_weather"))
        #expect(rendered.contains("\n</tools>\n\nTool usage guidelines:\n"))
        #expect(rendered.hasSuffix("""
            <|im_start|>user
            Weather in Paris?<|im_end|>
            <|im_start|>assistant
            <think>

            </think>

            <function name="get_weather"><param name="city">Paris</param><param name="days">2</param>\
            <param name="note"><![CDATA[a
            b]]></param></function><|im_end|>
            <|im_start|>user
            <tool_response>
            {"temp":12}
            </tool_response><|im_end|>
            <|im_start|>assistant
            <think>

            """), "rendered:\n\(rendered)")
    }

    /// The product file name maps to the slot, which runs on llama.cpp
    /// without an MTP head or a projector.
    @Test func productFileIsTheMiniCPM5MoESlot() {
        #expect(EngineCatalogDiscovery.productGGUFFiles["MiniCPM5-15B-A2.5B-Q4_K_M.gguf"] == .minicpm5_15b)
        #expect(EngineProductSlot.minicpm5_15b.engine == .llamaCpp)
        #expect(!EngineProductSlot.minicpm5_15b.requiresMTP)
        #expect(EngineCatalogDiscovery.productProjectorFiles[.minicpm5_15b] == nil)
        #expect(EngineProductSlot(modelID: "minicpm5-15b-a2.5b-q4_k_m") == .minicpm5_15b)
    }
}
