import Foundation
@testable import Mference
import Testing
@testable import MferenceEngine

@Suite("Recurrent text checkpoint")
struct LlamaCheckpointTests {
    @Test func pendingSlotLeavesRuntimeRoomAndReleasesOnDrop() throws {
        let mib = UInt64(1 << 20)
        func budget(extra: UInt64) -> LiveMemoryBudget {
            LiveMemoryBudget(snapshot: {
                LiveMemorySnapshot(physical: 16 << 30, free: (4 << 30) + extra * mib,
                                   inactive: 0, purgeable: 0, speculative: 0)
            })
        }
        let tight = budget(extra: 1536 + 51)
        #expect(LlamaRecurrentCheckpoint.reserve(limit: 52 << 20, loading: true, budget: tight) == nil)
        let roomy = budget(extra: 1536 + 52)
        do {
            let slot = try #require(LlamaRecurrentCheckpoint.reserve(
                limit: 52 << 20, loading: true, budget: roomy))
            withExtendedLifetime(slot) {
                #expect(slot.position == 0)
                #expect(roomy.reservedBytes(for: .prefixCache) == 52 * mib)
                #expect(roomy.grantableBytes(basis: .includingFileCache) == 1536 * mib)
            }
        }
        #expect(roomy.reservedBytes(for: .prefixCache) == 0)
        roomy.deliverPressure(.warning)
        #expect(LlamaRecurrentCheckpoint.reserve(limit: 52 << 20, budget: roomy) == nil)
        roomy.deliverPressure(.critical)
        #expect(LlamaRecurrentCheckpoint.reserve(limit: 52 << 20, budget: roomy) == nil)
    }

    @Test func previousAnswerChangesTheQuickHeader() throws {
        let template = try LlamaChatTemplate(source: LlamaChatTemplateFixtures.quickTemplate,
                                             bosToken: nil, eosToken: "<|im_end|>")
        let input = [MFTokenizer.Message(role: .user, content: "Which dock?")]
        let options = LlamaChatTemplate.keywordArguments(reasoningEffort: .off, preserveThinking: true,
                                                         readsEnableThinking: true)
        let first = try template.render(messages: input, tools: [], keywordArguments: options)
        let next = try template.render(messages: input + [.init(role: .assistant, content: "23"),
                                                          .init(role: .user, content: "Why?")],
                                       tools: [], keywordArguments: options)
        let marker = try #require(first.range(of: "<think>"))
        #expect(!next.hasPrefix(first))
        #expect(next.hasPrefix(first[..<marker.lowerBound] + "23"))
    }

    @Test func boundaryRequiresLongNewTextAndAHeader() {
        let tokens = [Int32](repeating: 42, count: 1011) + [8, 9, 10]
        func boundary(_ prompt: [Int32], after: Int = 0) -> Int? {
            LlamaRecurrentCheckpoint.boundary(in: prompt, think: 8, after: after)
        }
        #expect(boundary(tokens) == 1011)
        #expect(boundary(tokens, after: 1000) == nil)
        #expect(boundary([1, 8, 9]) == nil)
        #expect(boundary(tokens + [Int32](repeating: 1, count: 24)) == nil)
        #expect(boundary(Array(tokens.dropLast(3))) == nil)
    }

    @Test func onlyTrustedMatchingContiguousTextCanRewind() {
        var cache = LlamaPromptCache()
        cache.append([1, 2, 3, 4, 5])
        cache.commit()
        var cleared = 0
        var attempts = 0
        let saved = cache.begin(prompt: [1, 2, 3, 7], trim: { _ in false }, clear: { cleared += 1 }) {
            #expect($0 == 3)
            attempts += 1
            return 2
        }
        #expect(saved == 2 && attempts == 1 && cleared == 0)
        #expect(cache.tokens == [1, 2])
        cache.append([3, 7])
        // Cancellation before commit.
        let next = cache.begin(prompt: [1, 2, 3, 8], trim: { _ in false }, clear: { cleared += 1 }) { _ in
            attempts += 1
            return 2
        }
        #expect(next == 0 && attempts == 1 && cleared == 1)
        #expect(cache.tokens.isEmpty)
    }

    @Test func mismatchFailedRestoreOrMediaForcesClear() {
        for saved in [nil, 0, 3, -1] as [Int?] {
            var cache = LlamaPromptCache()
            cache.append([1, 2, 3])
            cache.commit()
            var cleared = false
            let reused = cache.begin(prompt: [1, 2, 4], trim: { _ in false },
                                     clear: { cleared = true }, rewind: { _ in saved })
            #expect(reused == 0 && cleared && cache.tokens.isEmpty)
        }
        var cache = LlamaPromptCache()
        cache.append([1, 2])
        cache.appendMedia([3], hash: "image")
        cache.commit()
        let reused = cache.begin(prompt: [1, 2, 4], trim: { _ in false },
                                 clear: {}, rewind: { _ in 2 })
        #expect(reused == 0)
    }

    @Test func admissionHonorsOptOutBudgetAndFamily() {
        let model = EngineModelDescriptor(id: "test", displayName: "test", engine: .llamaCpp,
            format: .gguf(.init(architecture: "qwen35", contextLength: 16384,
                                tensorCount: 1, nextNTensorCount: 0)),
            location: URL(filePath: "/unused"), sizeBytes: 0, contextLength: 16384, product: .quick)
        #expect(LlamaRecurrentCheckpoint.limit(for: model, options: .init(promptCacheMode: .off)) == 0)
        #expect(LlamaRecurrentCheckpoint.limit(for: model, options: .init(promptCacheBytes: .bytes(123))) == 123)
        #expect(LlamaRecurrentCheckpoint.limit(for: model, options: .init(promptCacheBytes: .bytes(1 << 30))) == 52 << 20)
    }
}
