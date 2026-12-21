import Foundation
import Mference
import Testing
@testable import MferenceEngine

@Suite("Gemma R4 chat contract", .serialized)
struct GemmaR4EngineTests {
    @Test func effortUsesGemmasTrainedNamesOnlyOnThatDialect() throws {
        let gemma = try LlamaChatTemplate(
            source: """
            {%- set effort_meaning = {"low":"short","medium":"normal","high":"deep"} -%}
            {%- if enable_thinking -%}<|channel>thought {{ effort_meaning[reasoning_effort] }}{%- else -%}direct{%- endif -%}
            """, bosToken: "<bos>", eosToken: "<eos>")
        let messages = [MFTokenizer.Message(role: .user, content: "Compare two options")]
        func render(_ effort: QwenReasoningEffort) throws -> String {
            try gemma.render(messages: messages, tools: [], keywordArguments: LlamaChatTemplate.keywordArguments(
                reasoningEffort: effort, preserveThinking: false, readsEnableThinking: gemma.readsEnableThinking,
                readsReasoningEffort: gemma.readsReasoningEffort, mediumEffortName: gemma.mediumEffortName,
                highEffortName: gemma.highEffortName))
        }
        #expect(try render(.off) == "direct")
        #expect(try render(.low) == "<|channel>thought short")
        #expect(try render(.medium) == "<|channel>thought normal")
        #expect(try render(.xhigh) == "<|channel>thought deep")
        let qwen = try LlamaChatTemplate(source: Qwen4TemplateFixtures.template, bosToken: nil, eosToken: "<|im_end|>")
        #expect(qwen.highEffortName == "xhigh")
    }

    // Deliberately opt-in. Run the project model preflight first, with no
    // other model or test process, only on the verified R4 + encoder pair.
    static let directory = ProcessInfo.processInfo.environment["MFERENCE_GEMMA_R4_DIRECTORY"]

    @Test(.enabled(if: directory != nil, "requires verified R4 and its image encoder"))
    func installedGemmaReadsSyntheticImagesAndReturnsToText() async throws {
        let folder = URL(fileURLWithPath: try #require(Self.directory), isDirectory: true)
        let catalog = EngineCatalogDiscovery.discover(roots: [], ggufDirectories: [folder])
        let descriptor = try #require(catalog.descriptor(for: EngineProductSlot.gemma4_12b.modelID))
        try #require(descriptor.visionProjector?.location.lastPathComponent == ProductWeights.gemmaR4Vision.fileName)
        let model = try await LlamaBackend().load(descriptor, options: .standardApp)
        do {
            try #require(model.traits.supportsVision)
            // Start with a compact text context, like a chat that later gains an attachment.
            let starter = MFTokenizer.Message(role: .user, content: "Write only the word river.")
            let (first, initial) = try await LlamaVisionInstalledTests.ask(model, [starter])
            print("Gemma initial text \(first.content) \(first.usage) \(first.timings)")
            #expect(first.content.trimmingCharacters(in: .whitespacesAndNewlines).lowercased() == "river")
            let initialWindow = try #require(initial.contextLimit)
            #expect(initialWindow <= 8_192)
            // The repeated single-token words make the second image require a resize.
            let longPrefix = "Background reading.\n" + String(repeating: " field", count: 8_230) + "\n"
            let pictures = [
                (try LlamaVisionInstalledTests.picture(text: "742"), "Read the number in this image. Reply with the digits only."),
                (try LlamaVisionInstalledTests.halves(), longPrefix + "Which two colours does this picture show? Name them only.")
            ]
            for (index, pair) in pictures.enumerated() {
                let question = MFTokenizer.Message(role: .user, content: pair.1)
                let (result, prepared) = try await LlamaVisionInstalledTests.ask(model, [question], media: [0: [pair.0]])
                print("Gemma image \(index + 1) \(result.content) \(result.usage) \(result.timings)")
                #expect(prepared.promptTokens.contains(EngineMedia.placeholderToken))
                #expect(result.usage.promptTokens == prepared.promptTokens.count)
                if index == 0 {
                    #expect(result.content.trimmingCharacters(in: .whitespacesAndNewlines) == "742")
                } else {
                    #expect(prepared.promptTokens.count > initialWindow)
                    let expanded = try #require(prepared.contextLimit)
                    #expect(expanded > initialWindow)
                    let text = result.content.lowercased()
                    #expect(text.contains("red") && text.contains("blue"))
                    #expect(!text.contains("742"))
                }
            }
            let plain = MFTokenizer.Message(role: .user, content: "Write only the word lantern.")
            let (result, prepared) = try await LlamaVisionInstalledTests.ask(model, [plain])
            print("Gemma text after images \(result.content) \(result.usage) \(result.timings)")
            #expect(!prepared.promptTokens.contains(EngineMedia.placeholderToken))
            #expect(result.content.trimmingCharacters(in: .whitespacesAndNewlines).lowercased() == "lantern")
        } catch {
            await model.unload()
            throw error
        }
        await model.unload()
    }
}
