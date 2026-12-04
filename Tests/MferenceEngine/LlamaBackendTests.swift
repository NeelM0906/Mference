import CryptoKit
import Foundation
import Mference
import Testing
@testable import MferenceEngine

/// Model-free tests of the llama.cpp backend: template rendering against
/// llama.cpp's own renders, the thinking switch, UTF-8 streaming, stop-string
/// assembly, and load errors. Real-model behaviour (token identity with the
/// upstream tools) is checked by the engine program's G6 runs.
@Suite("Llama backend")
struct LlamaBackendTests {
    // MARK: Chat template

    @Test(arguments: LlamaChatTemplateFixtures.cases.map(\.name))
    func rendersLikeLlamaCpp(_ name: String) throws {
        let fixture = try #require(LlamaChatTemplateFixtures.cases.first { $0.name == name })
        let template = try LlamaChatTemplate(source: LlamaChatTemplateFixtures.quickTemplate,
                                             bosToken: nil, eosToken: "<|im_end|>")
        // The fixtures' upstream renders pass enable_thinking explicitly;
        // the engine leaves it unset unless the request chose an effort, which
        // this template renders the same as `false`.
        let effort: QwenReasoningEffort? = fixture.enableThinking ? .xhigh : nil
        let rendered = try template.render(
            messages: try Self.messages(fixture.messagesJSON),
            tools: try fixture.toolsJSON.map(Self.tools) ?? [],
            keywordArguments: LlamaChatTemplate.keywordArguments(
                reasoningEffort: effort, preserveThinking: false,
                readsEnableThinking: template.readsEnableThinking))
        #expect(rendered == fixture.expected, "rendered:\n\(rendered)")
    }

    @Test func fixtureTemplateIsTheQuickGGUFTemplate() {
        let digest = SHA256.hash(data: Data(LlamaChatTemplateFixtures.quickTemplate.utf8))
            .map { String(format: "%02x", $0) }.joined()
        #expect(digest == LlamaChatTemplateFixtures.quickTemplateSHA256)
    }

    @Test func thinkingSwitchFollowsReasoningEffort() {
        func kwargs(_ effort: QwenReasoningEffort?, reads: Bool = true) -> Bool? {
            LlamaChatTemplate.keywordArguments(reasoningEffort: effort, preserveThinking: false,
                                               readsEnableThinking: reads)["enable_thinking"] as? Bool
        }
        #expect(kwargs(nil) == nil)
        #expect(kwargs(.off) == false)
        #expect(kwargs(.low) == true)
        #expect(kwargs(.medium) == true)
        #expect(kwargs(.xhigh) == true)
        #expect(kwargs(.xhigh, reads: false) == nil)

        func effort(_ value: QwenReasoningEffort?) -> String? {
            LlamaChatTemplate.keywordArguments(reasoningEffort: value, preserveThinking: false,
                                               readsEnableThinking: true,
                                               readsReasoningEffort: true)["reasoning_effort"] as? String
        }
        #expect(effort(nil) == nil)
        #expect(effort(.off) == nil)
        #expect(effort(.low) == "low")
        #expect(effort(.medium) == "medium")
        #expect(effort(.xhigh) == "xhigh")
    }

    @Test func mediumEffortTakesTheTemplatesOwnName() throws {
        // Qwen 3.8's source template names xhigh, medium and low; Qwen4's names
        // xhigh, high, low and off and raises on any other level.
        let qwen38 = try LlamaChatTemplate(
            source: "{%- if reasoning_effort not in ('xhigh', 'medium', 'low') %}{{ raise_exception('bad') }}{% endif %}{{ reasoning_effort }}",
            bosToken: nil, eosToken: nil)
        let qwen4 = try LlamaChatTemplate(
            source: "{%- set reasoning_effort = reasoning_effort | default(none) -%}"
                + "{%- if reasoning_effort is not none and reasoning_effort not in ('xhigh', 'high', 'low', 'off') -%}"
                + "{{- raise_exception('Unexpected reasoning effort') -}}{%- endif -%}"
                + "{{ reasoning_effort if reasoning_effort is not none else 'high' }}",
            bosToken: nil, eosToken: nil)
        #expect(qwen38.mediumEffortName == "medium")
        #expect(qwen4.mediumEffortName == "high")
        let messages = [MFTokenizer.Message(role: .user, content: "hi")]
        func render(_ template: LlamaChatTemplate, _ effort: QwenReasoningEffort?) throws -> String {
            try template.render(messages: messages, tools: [], keywordArguments: LlamaChatTemplate.keywordArguments(
                reasoningEffort: effort, preserveThinking: false,
                readsEnableThinking: template.readsEnableThinking,
                readsReasoningEffort: template.readsReasoningEffort,
                mediumEffortName: template.mediumEffortName))
        }
        #expect(try render(qwen4, .medium) == "high")
        #expect(try render(qwen4, .xhigh) == "xhigh")
        #expect(try render(qwen4, .low) == "low")
        #expect(try render(qwen4, nil) == "high")
        #expect(try render(qwen38, .medium) == "medium")

        // `enable_thinking: true` alone (the server marks its effort as from
        // the switch) sends no level, as llama-server does: Qwen4 renders its
        // own default, `high`, where an explicit xhigh renders `xhigh`.
        let byswitch = LlamaChatTemplate.keywordArguments(
            reasoningEffort: .xhigh, preserveThinking: false, readsEnableThinking: true,
            readsReasoningEffort: true, mediumEffortName: "high", effortFromThinkingSwitch: true)
        #expect(byswitch["enable_thinking"] as? Bool == true)
        #expect(byswitch["reasoning_effort"] == nil)
        #expect(try qwen4.render(messages: messages, tools: [], keywordArguments: byswitch) == "high")
        // A template without the switch keeps the level: dropping it would
        // leave such a template with no thinking request at all.
        let effortOnly = LlamaChatTemplate.keywordArguments(
            reasoningEffort: .xhigh, preserveThinking: false, readsEnableThinking: false,
            readsReasoningEffort: true, effortFromThinkingSwitch: true)
        #expect(effortOnly["reasoning_effort"] as? String == "xhigh")
        #expect(effortOnly["enable_thinking"] == nil)
    }

    @Test func defaultRenderOfQuickClosesThinking() throws {
        let template = try LlamaChatTemplate(source: LlamaChatTemplateFixtures.quickTemplate,
                                             bosToken: nil, eosToken: "<|im_end|>")
        let messages = [MFTokenizer.Message(role: .user, content: "hi")]
        let plain = try template.render(messages: messages, tools: [])
        #expect(plain.hasSuffix("<|im_start|>assistant\n<think>\n\n</think>\n\n"))
        let thinking = try template.render(
            messages: messages, tools: [],
            keywordArguments: LlamaChatTemplate.keywordArguments(
                reasoningEffort: .medium, preserveThinking: false, readsEnableThinking: true))
        #expect(thinking.hasSuffix("<|im_start|>assistant\n<think>\n"))
    }

    /// Like llama.cpp's renderer, a BOS/EOS the template prints is dropped when
    /// tokenization adds that token itself, so it is never doubled.
    @Test func implicitSpecialTokensAreNotDoubled() throws {
        let template = try LlamaChatTemplate(
            source: "{{ bos_token }}{% for m in messages %}{{ m['content'] }}{% endfor %}{{ eos_token }}",
            bosToken: "<s>", eosToken: "</s>")
        let rendered = try template.render(messages: [MFTokenizer.Message(role: .user, content: "hi")],
                                           tools: [])
        #expect(rendered == "<s>hi</s>")
        #expect(template.strippingImplicitSpecialTokens(rendered, addsBOS: true, addsEOS: false) == "hi</s>")
        #expect(template.strippingImplicitSpecialTokens(rendered, addsBOS: false, addsEOS: true) == "<s>hi")
        #expect(template.strippingImplicitSpecialTokens(rendered, addsBOS: false, addsEOS: false) == rendered)
        let quick = try LlamaChatTemplate(source: LlamaChatTemplateFixtures.quickTemplate,
                                          bosToken: nil, eosToken: "<|im_end|>")
        let prompt = try quick.render(messages: [MFTokenizer.Message(role: .user, content: "hi")], tools: [])
        #expect(quick.strippingImplicitSpecialTokens(prompt, addsBOS: false, addsEOS: false) == prompt)
    }

    @Test func malformedTemplateIsALoadError() {
        #expect(throws: LlamaBackendError.self) {
            _ = try LlamaChatTemplate(source: "{% if %}", bosToken: nil, eosToken: nil)
        }
    }

    // MARK: Streaming text

    @Test func utf8StreamHoldsSplitCharacters() {
        var stream = LlamaUTF8Stream()
        let bytes = Array("a→é🙂".utf8)
        var text = ""
        for byte in bytes { text += stream.push([byte]) }
        text += stream.finish()
        #expect(text == "a→é🙂")

        var partial = LlamaUTF8Stream()
        #expect(partial.push([0xF0, 0x9F]) == "")
        #expect(partial.push([0x99, 0x82, 0x41]) == "🙂A")
    }

    @Test func utf8StreamReplacesInvalidBytes() {
        var stream = LlamaUTF8Stream()
        #expect(stream.push([0x41, 0xFF, 0x42]) == "A\u{FFFD}B")
        #expect(stream.push([0xE2, 0x82]) == "")
        #expect(stream.finish() == "\u{FFFD}")
    }

    @Test func assemblerAppliesStopStringsToContentOnly() {
        let events = Collector<EngineEvent>()
        var assembler = LlamaEventAssembler(stops: ["END"]) { events.append($0) }
        assembler.take([.content("Hello E")])
        #expect(!assembler.isStopped)
        assembler.take([.content("ND world")])
        #expect(assembler.isStopped)
        assembler.finish()
        #expect(assembler.content == "Hello ")
        #expect(events.all == [.content("Hello ")])
    }

    @Test func assemblerReleasesHeldPrefixAtFinish() {
        let events = Collector<EngineEvent>()
        var assembler = LlamaEventAssembler(stops: ["STOP"]) { events.append($0) }
        assembler.take([.content("ends with ST")])
        assembler.finish()
        #expect(assembler.content == "ends with ST")
        #expect(!assembler.isStopped)
        #expect(events.all.map { if case .content(let text) = $0 { text } else { "" } }.joined()
                == "ends with ST")
    }

    @Test func assemblerForwardsToolCalls() {
        let events = Collector<EngineEvent>()
        var assembler = LlamaEventAssembler(stops: []) { events.append($0) }
        let call = ParsedToolCall(id: "call_1", name: "get_weather",
                                  arguments: .object(["city": .string("Paris")]),
                                  argumentsJSON: #"{"city":"Paris"}"#)
        assembler.take([.toolCall(call)])
        #expect(assembler.toolCalls == [call])
        #expect(events.all == [.toolCall(call)])
    }

    // MARK: Prompt-prefix reuse

    /// A committed record is reused when the next prompt extends it: `begin`
    /// must read the record before it marks it untrusted.
    @Test func promptCacheReusesAnExtendedPrompt() {
        var cache = LlamaPromptCache()
        var cleared = 0
        #expect(cache.begin(prompt: [1, 2, 3], trim: { _ in true }, clear: { cleared += 1 }) == 0)
        cache.append([1, 2, 3, 7, 8])
        cache.commit()
        let reused = cache.begin(prompt: [1, 2, 3, 7, 8, 9, 10],
                                 trim: { _ in Issue.record("no trim for an extension"); return false },
                                 clear: { cleared += 1 })
        #expect(reused == 5)
        // an empty record over an empty memory needs no clear either
        #expect(cleared == 0)
        #expect(!cache.isTrusted)
    }

    @Test func promptCacheClearsAfterAnUncommittedRequest() {
        var cache = LlamaPromptCache()
        _ = cache.begin(prompt: [1, 2], trim: { _ in true }, clear: {})
        cache.append([1, 2, 5])
        // no commit: the request failed or was cancelled
        var cleared = false
        #expect(cache.begin(prompt: [1, 2, 5, 6], trim: { _ in true }, clear: { cleared = true }) == 0)
        #expect(cleared)
        #expect(cache.tokens.isEmpty)
    }

    @Test func promptCacheTrimsOrClearsADivergentPrompt() {
        var cache = LlamaPromptCache()
        _ = cache.begin(prompt: [1], trim: { _ in true }, clear: {})
        cache.append([1, 2, 3, 4])
        cache.commit()
        var trimmedAt: Int?
        #expect(cache.begin(prompt: [1, 2, 9, 9], trim: { trimmedAt = $0; return true }, clear: {}) == 2)
        #expect(trimmedAt == 2)
        #expect(cache.tokens == [1, 2])

        cache.commit()
        var cleared = false
        // a recurrent state that cannot roll back
        #expect(cache.begin(prompt: [1, 7], trim: { _ in false }, clear: { cleared = true }) == 0)
        #expect(cleared)
    }

    @Test func promptCacheLeavesOneTokenToDecode() {
        var cache = LlamaPromptCache()
        _ = cache.begin(prompt: [1], trim: { _ in true }, clear: {})
        cache.append([1, 2, 3])
        cache.commit()
        var trimmedAt: Int?
        #expect(cache.begin(prompt: [1, 2, 3], trim: { trimmedAt = $0; return true }, clear: {}) == 2)
        #expect(trimmedAt == 2)
    }

    @Test func promptCacheInvalidateForgetsTheRecord() {
        var cache = LlamaPromptCache()
        _ = cache.begin(prompt: [1], trim: { _ in true }, clear: {})
        cache.append([1, 2])
        cache.commit()
        cache.invalidate()
        var cleared = false
        #expect(cache.begin(prompt: [1, 2, 3], trim: { _ in true }, clear: { cleared = true }) == 0)
        #expect(cleared)
    }

    // MARK: Sampling

    /// Request values beyond Int32 (validated as any nonnegative Int) must
    /// build a chain, not trap: the penalty window is clamped to the context
    /// and top-k to the vocabulary, where they mean the same thing.
    @Test func samplerClampsOversizedWindows() {
        var config = GenerationConfig(temperature: 0.7, topK: Int.max, repetitionPenalty: 1.1,
                                      repeatLastN: Int.max)
        _ = LlamaSampler(config: config, vocabularySize: 1_000, contextSize: 4_096)
        config.repeatLastN = -1
        _ = LlamaSampler(config: config, vocabularySize: 1_000, contextSize: 4_096)
    }

    // MARK: GPU offload

    /// `gpuLayerCount` is the whole offload decision: full Metal offload on
    /// devices with llama.cpp's fast paths, CPU otherwise, override last.
    @Test func gpuLayerCountFollowsDeviceCapability() {
        #expect(LlamaBackend.gpuLayerCount(supportsFastPaths: true) == -1)
        #expect(LlamaBackend.gpuLayerCount(supportsFastPaths: false) == 0)
    }

    @Test func gpuLayerCountHonorsOverride() {
        #expect(LlamaBackend.gpuLayerCount(supportsFastPaths: true, override: 8) == 8)
        #expect(LlamaBackend.gpuLayerCount(supportsFastPaths: false, override: -1) == -1)
    }

    // MARK: Loading

    @Test func refusesANativeDescriptor() async {
        let descriptor = EngineModelDescriptor(
            id: "native", displayName: "native", engine: .mference,
            format: .gturbo(family: .qwen36, checkpointID: nil),
            location: URL(fileURLWithPath: "/nonexistent.gturbo"),
            sizeBytes: 0, contextLength: 4096, product: nil)
        await #expect(throws: LlamaBackendError.notGGUF("native")) {
            _ = try await LlamaBackend().load(descriptor, options: EngineLoadOptions())
        }
    }

    @Test func missingGGUFFailsToLoad() async {
        let path = FileManager.default.temporaryDirectory
            .appendingPathComponent("llama-backend-missing-\(UUID().uuidString).gguf")
        let descriptor = EngineModelDescriptor(
            id: "missing", displayName: "missing", engine: .llamaCpp,
            format: .gguf(EngineGGUFMetadata(architecture: "qwen35", contextLength: 4096,
                                             tensorCount: 0, nextNTensorCount: 0)),
            location: path, sizeBytes: 0, contextLength: 4096, product: nil)
        await #expect(throws: LlamaBackendError.modelLoadFailed(path.path)) {
            _ = try await LlamaBackend().load(descriptor, options: EngineLoadOptions())
        }
    }

    // MARK: Fixture decoding (OpenAI JSON → runtime chat types)

    static func messages(_ json: String) throws -> [MFTokenizer.Message] {
        let items = try JSONDecoder().decode([OpenAIMessage].self, from: Data(json.utf8))
        return try items.map { item in
            let role = try #require(MFTokenizer.Role(rawValue: item.role))
            let calls = try (item.tool_calls ?? []).map { call in
                MFTokenizer.HistoricalToolCall(
                    id: call.id, name: call.function.name,
                    arguments: try JSONDecoder().decode(JSONValue.self,
                                                        from: Data(call.function.arguments.utf8)))
            }
            return MFTokenizer.Message(role: role, content: item.content, toolCalls: calls,
                                       toolCallID: item.tool_call_id,
                                       reasoningContent: item.reasoning_content)
        }
    }

    static func tools(_ json: String) throws -> [MFTokenizer.FunctionDefinition] {
        try JSONDecoder().decode([OpenAITool].self, from: Data(json.utf8)).map {
            MFTokenizer.FunctionDefinition(name: $0.function.name,
                                           description: $0.function.description,
                                           parameters: $0.function.parameters)
        }
    }

    private struct OpenAIMessage: Decodable {
        struct Call: Decodable {
            struct Function: Decodable { let name: String; let arguments: String }
            let id: String
            let function: Function
        }
        let role: String
        let content: String?
        let tool_calls: [Call]?
        let tool_call_id: String?
        let reasoning_content: String?
    }

    private struct OpenAITool: Decodable {
        struct Function: Decodable {
            let name: String
            let description: String
            let parameters: JSONValue
        }
        let function: Function
    }
}
