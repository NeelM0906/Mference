import Foundation
import Mference
import Testing
@testable import MferenceEngine

/// Exercise Quick's recurrent rollback with the same context and template as chat.
@Suite(.serialized)
struct LlamaQuickReuseInstalledTests {
    static let path = ProcessInfo.processInfo.environment["MFERENCE_QUICK_REUSE_GGUF"]

    @Test(.enabled(if: path?.hasPrefix("/") == true, "set MFERENCE_QUICK_REUSE_GGUF"))
    func documentFollowUp() async throws {
        let url = URL(fileURLWithPath: try #require(Self.path))
        let metadata = try EngineGGUFReader.read(url: url)
        let descriptor = EngineModelDescriptor(
            id: url.lastPathComponent, displayName: url.lastPathComponent, engine: .llamaCpp,
            format: .gguf(metadata), location: url, sizeBytes: 0,
            contextLength: try #require(metadata.contextLength), product: .quick)
        let loaded = try await LlamaBackend().load(descriptor, options: .init())
        do {
            let model = try #require(loaded as? LlamaModel)
            try #require(model.traits.maxContext == 32_768 && !model.traits.usesDraftDecoding)
            try await Self.exercise(model)
        } catch {
            await loaded.unload()
            throw error
        }
        await loaded.unload()
    }

    private static func exercise(_ model: LlamaModel) async throws {
        typealias Message = MFTokenizer.Message
        let rows = (1...100).map { "Parcel \($0) is awaiting collection." }.joined(separator: "\n")
        func document(_ color: String) -> [Message] {
            [.init(role: .system, content: "Answer with a single word."),
             .init(role: .user, content: "The dispatch code is \(color).\n\(rows)\nWhat is the dispatch code?")]
        }
        func run(_ messages: [Message]) async throws -> (EngineCompletion, [Int32]) {
            let request = EngineRequest(messages: messages, generationConfig: GenerationConfig(temperature: 0),
                                        maximumCompletionTokens: 16, reasoningEffort: .off, preserveThinking: true)
            let prepared = try await model.prepare(request)
            let answer = try await model.generate(prepared) { _ in }
            print("Quick prompt=\(prepared.promptTokens.count) cached=\(answer.usage.cachedPromptTokens ?? -1)")
            return (answer, await model.lastSampledTokens)
        }
        let (first, _) = try await run(document("violet"))
        #expect(first.usage.cachedPromptTokens == 0)
        #expect(first.content.lowercased().contains("violet"))
        let history = document("violet") + [
            Message(role: .assistant, content: first.content, reasoningContent: first.reasoningContent),
            Message(role: .user, content: "Repeat the dispatch code.")
        ]
        let (warm, tokens) = try await run(history)
        #expect((warm.usage.cachedPromptTokens ?? 0) >= first.usage.promptTokens - 16)
        await model.discardCachedPrompt()
        let (cold, control) = try await run(history)
        #expect(cold.usage.cachedPromptTokens == 0)
        #expect(tokens == control && warm.content == cold.content)
        #expect(warm.content.lowercased().contains("violet"))
        let (edited, _) = try await run(document("orange"))
        #expect(edited.usage.cachedPromptTokens == 0)
        #expect(edited.content.lowercased().contains("orange"))
    }
}
