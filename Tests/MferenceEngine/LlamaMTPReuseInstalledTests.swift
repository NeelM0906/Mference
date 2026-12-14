import Foundation
import Mference
import Testing
@testable import MferenceEngine

/// An opt-in short regression for one installed GGUF, with a forced full
/// prefill on the same loaded model as the control. Tool history is synthetic.
@Suite("MTP prefix reuse on an installed GGUF", .serialized)
struct LlamaMTPReuseInstalledTests {
    static let path = ProcessInfo.processInfo.environment["MFERENCE_MTP_REUSE_GGUF"]

    @Test(.enabled(if: path?.hasPrefix("/") == true, "set MFERENCE_MTP_REUSE_GGUF to an absolute GGUF path"))
    func shortRequests() async throws {
        let url = URL(fileURLWithPath: try #require(Self.path))
        let metadata = try EngineGGUFReader.read(url: url)
        try #require(metadata.hasMTP)
        let descriptor = EngineModelDescriptor(
            id: url.lastPathComponent, displayName: url.lastPathComponent, engine: .llamaCpp,
            format: .gguf(metadata), location: url, sizeBytes: 0,
            contextLength: metadata.contextLength ?? 4096, product: nil)
        let loaded = try await LlamaBackend().load(descriptor, options: .init())
        do {
            let model = try #require(loaded as? LlamaModel)
            try #require(model.traits.maxContext == 32_768)
            try #require(model.traits.usesDraftDecoding)
            #expect(model.traits.reusesPromptPrefixes)
            print("MTP model=\(url.lastPathComponent) context=\(model.traits.maxContext) max_new=16")
            try await Self.exercise(model)
        } catch {
            await loaded.unload()
            throw error
        }
        await loaded.unload()
    }

    private struct Sample {
        let prompt: [Int32]
        let tokens: [Int32]
        let result: EngineCompletion
    }

    private static func exercise(_ model: LlamaModel) async throws {
        typealias Message = MFTokenizer.Message
        typealias Tool = MFTokenizer.FunctionDefinition

        func run(_ label: String, _ messages: [Message], tools: [Tool] = [],
                 cold: Bool = false, defaultThinking: Bool = false) async throws -> Sample {
            if cold { await model.discardCachedPrompt() }
            let request = EngineRequest(
                messages: messages, tools: tools, generationConfig: GenerationConfig(temperature: 0, seed: 20260721),
                maximumCompletionTokens: 16, reasoningEffort: defaultThinking ? nil : .off,
                preserveThinking: true)
            let prepared = try await model.prepare(request)
            try #require(prepared.promptTokens.count < 384, "Only short inputs are allowed")
            let result = try await model.generate(prepared) { _ in }
            let tokens = await model.lastSampledTokens
            let cached = try #require(result.usage.cachedPromptTokens)
            #expect(result.timings.draftTokensProposed != nil)
            #expect(cached >= 0 && cached < prepared.promptTokens.count)
            if cold { #expect(cached == 0) }
            #expect(!tokens.isEmpty && tokens.count <= 16)
            print("MTP case=\(label) prompt=\(prepared.promptTokens.count) cached=\(cached) output=\(tokens.count)")
            return Sample(prompt: prepared.promptTokens, tokens: tokens, result: result)
        }

        func compare(_ label: String, _ messages: [Message], after prior: Sample, tools: [Tool] = []) async throws {
            let warm = try await run(label + "_warm", messages, tools: tools)
            let cold = try await run(label + "_cold", messages, tools: tools, cold: true)
            let shared = zip(prior.prompt, warm.prompt).prefix { pair in pair.0 == pair.1 }.count
            let cached = try #require(warm.result.usage.cachedPromptTokens)
            print("MTP pair=\(label) shared_prompt=\(shared) equal_tokens=\(warm.tokens == cold.tokens)")
            #expect(warm.prompt == cold.prompt)
            #expect(warm.tokens == cold.tokens)
            #expect(warm.result.finishReason == cold.result.finishReason)
            if shared >= prior.prompt.count - 1 { #expect(cached >= prior.prompt.count - 1) }
            if label == "repeat" { #expect(cached == warm.prompt.count - 1) }
            #expect(cached > 0)
            let consumed = prior.prompt + prior.tokens.dropLast()
            #expect(warm.prompt.prefix(cached).elementsEqual(consumed.prefix(cached)))
        }

        let notes: [Message] = [
            .init(role: .system, content: "Answer with one name only."),
            .init(role: .user, content: "Maya owns design, Leo owns testing and Jo owns launch. Who owns design?")
        ]
        let seed = try await run("seed", notes, cold: true)
        try await compare("repeat", notes, after: seed)
        let followUp = notes + [
            Message(role: .assistant, content: seed.result.content, reasoningContent: seed.result.reasoningContent),
            Message(role: .user, content: "Who owns testing?")
        ]
        try await compare("followup", followUp, after: seed)
        let edited = try await run("edit", [.init(role: .user, content: "Reply BLUE.")])
        #expect(edited.result.usage.cachedPromptTokens == 0)

        let tools = [Tool(name: "stock", description: "Get stock count",
                          parameters: .object(["type": .string("object"), "properties": .object([:])]))]
        let question = [Message(role: .user, content: "Check stock. Reply with just the number.")]
        let agent = try await run("tool_seed", question, tools: tools, cold: true)
        let call = MFTokenizer.HistoricalToolCall(id: "stock1", name: "stock", arguments: .object([:]))
        let history = question + [
            Message(role: .assistant, content: "", toolCalls: [call]),
            Message(role: .tool, content: "42", toolCallID: call.id)
        ]
        try await compare("tool_result", history, after: agent, tools: tools)
        // Repeat the model’s default reasoning prompt at a generation cap.
        let thinking = try await run("default_seed", notes, cold: true, defaultThinking: true)
        let again = try await run("default_repeat", notes, defaultThinking: true)
        #expect(again.tokens == thinking.tokens)
        #expect(again.result.usage.cachedPromptTokens == thinking.prompt.count - 1)

        // Simulate Stop while generated text is being delivered. Neither
        // the target nor the drafter may resume the interrupted request.
        let interrupted = Task {
            let request = EngineRequest(messages: notes, generationConfig: GenerationConfig(temperature: 0),
                                        maximumCompletionTokens: 16, reasoningEffort: .off)
            let prepared = try await model.prepare(request)
            return try await model.generate(prepared) { _ in
                withUnsafeCurrentTask { $0?.cancel() }
            }
        }
        do {
            _ = try await interrupted.value
            Issue.record("Generation did not cancel")
        } catch is CancellationError {}
        let retry = try await run("retry", notes)
        #expect(retry.result.usage.cachedPromptTokens == 0)
        #expect(retry.tokens == seed.tokens)
    }
}
