import Foundation
import Testing
import MferenceEngine

@Suite("EngineCatalog and identifiers")
struct EngineCatalogTests {
    @Test func modelsAreSortedAndLookedUpByIdentifier() throws {
        let catalog = EngineCatalog(models: [FakeEngineBackend.descriptor(id: "b"),
                                             FakeEngineBackend.descriptor(id: "a")])
        #expect(catalog.models.map(\.id) == ["a", "b"])
        #expect(catalog.descriptor(for: "b")?.id == "b")
        #expect(try catalog.resolve("a").id == "a")
        #expect(throws: EngineError.unknownModel("c")) { try catalog.resolve("c") }
    }

    @Test func duplicateIdentifiersKeepTheFirstAndReportTheRest() {
        let first = FakeEngineBackend.descriptor(id: "a")
        let second = EngineModelDescriptor(id: "a", displayName: "a", engine: .llamaCpp,
                                           format: first.format,
                                           location: URL(fileURLWithPath: "/zzz/a"),
                                           sizeBytes: 0, contextLength: 1, product: nil)
        let catalog = EngineCatalog(models: [second, first])
        #expect(catalog.models == [first])
        #expect(catalog.skipped.map(\.location) == [second.location])
    }

    @Test func declinedModelsResolveToTheirReason() {
        let catalog = EngineCatalog(models: [], skipped: [
            EngineCatalogSkip(location: URL(fileURLWithPath: "/m"), reason: "gated", modelID: "m"),
        ])
        #expect(catalog.unavailableReason(for: "m") == "gated")
        #expect(throws: EngineError.modelNotRunnable(id: "m", reason: "gated")) { try catalog.resolve("m") }
    }

    @Test func productSlotsHaveStableIdentifiers() {
        #expect(EngineProductSlot.shipping == [.gemma4_12b, .minicpm5_15b, .swiftQwen4, .k2Horizon_3_7b,
                                               .museGlimmer30B])
        #expect(EngineProductSlot.allCases == EngineProductSlot.shipping)
        #expect(EngineProductSlot.allCases.map(\.modelID) == [
            "gemma4-12b-mference-v2-r4-q4_k_m", "minicpm5-15b-a2.5b-q4_k_m", "swift-qwen4-35b-a3b-iq2_s",
            "k2-horizon-3.7b-pareto-q5_k_m", "muse-glimmer-1.5-30b-exact-qad-2.5bpw",
        ])
        #expect(EngineProductSlot.allCases.allSatisfy { $0.engine == .llamaCpp })
        let eightGiB: UInt64 = 8 << 30
        let sixteenGiB: UInt64 = 16 << 30
        let thirtyTwoGiB: UInt64 = 32 << 30
        let minimumMemory: [UInt64?] = EngineProductSlot.allCases.map(\.minimumPhysicalMemory)
        let expectedMinimumMemory: [UInt64?] = [
            sixteenGiB, sixteenGiB, thirtyTwoGiB, eightGiB, thirtyTwoGiB,
        ]
        #expect(minimumMemory == expectedMinimumMemory)
        #expect(EngineProductSlot.gemma4_12b.displayName == "Mezzo 12B")
        #expect(EngineProductSlot.k2Horizon_3_7b.displayName == "Pico 3.7B")
        #expect(EngineProductSlot.museGlimmer30B.displayName == "Alto 30B")
        for slot in EngineProductSlot.allCases {
            #expect(EngineProductSlot(modelID: slot.modelID) == slot)
        }
        #expect(EngineProductSlot(modelID: "qwen3.5-4b") == nil)
    }

    @Test func resolvedContextIsCapped() {
        let gguf = FakeEngineBackend.descriptor(id: "g", engine: .llamaCpp, contextLength: 262_144)
        #expect(gguf.resolvedContext(requested: nil) == EngineModelDescriptor.defaultGGUFContext)
        #expect(gguf.resolvedContext(requested: 8_192) == 8_192)
        let small = FakeEngineBackend.descriptor(id: "s", engine: .llamaCpp, contextLength: 4_096)
        #expect(small.resolvedContext(requested: nil) == 4_096)
        #expect(small.resolvedContext(requested: 1_000_000) == 4_096)

        let defaults = EngineLoadOptions()
        #expect(gguf.resolvedContext(options: defaults) == EngineModelDescriptor.defaultGGUFContext)
        let custom = EngineLoadOptions(ggufMaxContext: 8_192)
        #expect(gguf.resolvedContext(options: custom) == 8_192)
    }

    @Test func wireSpellingsAreStable() {
        #expect(EngineKind.llamaCpp.rawValue == "llama.cpp")
        #expect(EngineFinishReason.toolCalls.rawValue == "tool_calls")
        #expect(EnginePromptCacheMode.multiPrefix.rawValue == "multi-prefix")
    }

    @Test func toolTemplateIsNeededForToolsAndToolHistory() {
        let plain = EngineRequest(messages: [.init(role: .user, content: "hi")], maximumCompletionTokens: 1)
        #expect(!plain.needsToolTemplate)
        let withTool = EngineRequest(messages: [.init(role: .tool, content: "42")], maximumCompletionTokens: 1)
        #expect(withTool.needsToolTemplate)
    }
}
