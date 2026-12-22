import Foundation
@testable import Mference
import Testing
@testable import MferenceEngine

@Suite("Swift-Qwen4 recurrent checkpoint")
struct SwiftQwen4CheckpointTests {
    private func fixture(_ product: EngineProductSlot = .swiftQwen4, architecture: String = "qwen4exp",
                         hasHead: Bool = true, extra: UInt64 = 0) -> EngineModelDescriptor {
        let size = ProductWeights.swiftQwen4.sizeBytes + ProductWeights.swiftQwen4Table.sizeBytes
        return EngineModelDescriptor(id: product.modelID, displayName: "Synthetic", engine: .llamaCpp,
            format: .gguf(.init(architecture: architecture, contextLength: 1_048_576, tensorCount: 912,
                                nextNTensorCount: hasHead ? 6 : 0)),
            location: URL(filePath: "/unused"), sizeBytes: size + extra, contextLength: 1_048_576, product: product)
    }

    @Test func onlyThePinnedNonDraftingModelGetsOneBoundedState() {
        let swift = fixture()
        var options = LlamaKVCapacity.resolved(swift, options: .standardApp, physical: 32 << 30)
        #expect(options.draftDecoding == .off)
        let cap = 64 << 20
        options.promptCacheBytes = .bytes(2 * cap)
        #expect(LlamaRecurrentCheckpoint.limit(for: swift, options: options) == cap)
        options.promptCacheMode = .singlePrefix
        #expect(LlamaRecurrentCheckpoint.limit(for: swift, options: options) == cap)
        for other in [fixture(.qwen4), fixture(architecture: "qwen35"), fixture(extra: 1), fixture(hasHead: false)] {
            #expect(LlamaRecurrentCheckpoint.limit(for: other, options: options) == 0)
        }
        options.draftDecoding = .automatic
        #expect(LlamaRecurrentCheckpoint.limit(for: swift, options: options) == 0)
        options.draftDecoding = .off
        options.promptCacheMode = .off
        #expect(LlamaRecurrentCheckpoint.limit(for: swift, options: options) == 0)
        options.promptCacheMode = .multiPrefix
        for bytes in [-1, 0, 52 << 20, cap - 1] {
            options.promptCacheBytes = .bytes(bytes)
            #expect(LlamaRecurrentCheckpoint.limit(for: swift, options: options) == 0)
        }
    }

    @Test func aCheckpointNeverUsesTheMappedStartupAllowanceOrHigherPressure() {
        let host = LiveMemoryBudget(snapshot: {
            LiveMemorySnapshot(physical: 32 << 30, free: 16 << 30, inactive: 0, purgeable: 0, speculative: 0)
        })
        #expect(LlamaRecurrentCheckpoint.initialSlot(limit: 64 << 20, savings: 256 << 20, budget: host) == nil)
        host.deliverPressure(.warning)
        #expect(LlamaRecurrentCheckpoint.reserve(limit: 64 << 20, budget: host) == nil)
        host.deliverPressure(.critical)
        #expect(LlamaRecurrentCheckpoint.reserve(limit: 64 << 20, budget: host) == nil)
        #expect(host.reservedBytes(for: .prefixCache) == 0)
    }

    @Test(arguments: [false, true])
    func cancelledBatchDrainsBeforeImmediateRetry(_ recorded: Bool) {
        let prefix: [Int32] = [11, 22]
        var cache = LlamaPromptCache()
        cache.append(prefix)
        cache.commit()
        let reused = cache.begin(prompt: prefix + [33], trim: { _ in false },
                                 clear: { Issue.record("unexpected cold start") })
        #expect(reused == prefix.count)

        // A cancelled llama_decode may already have queued its write when
        // cancellation is noticed, even before the new tokens are recorded.
        if recorded { cache.append([33]) }
        var events: [String] = []
        let abandoned = cache.abandonIfUntrusted(synchronize: { events.append("drain") })
        #expect(abandoned)
        #expect(!cache.isTrusted && cache.tokens.isEmpty)
        let retried = cache.begin(prompt: prefix + [44], trim: { _ in
            Issue.record("trimmed a cancelled state")
            return false
        }, clear: { events.append("clear") }, rewind: { _ in
            Issue.record("restored a cancelled state")
            return nil
        })
        #expect(retried == 0 && events == ["drain", "clear"])
    }

    @Test func aRejectionBeforeBeginKeepsTheCommittedPrefix() {
        var cache = LlamaPromptCache()
        cache.append([11, 22])
        cache.commit()
        let abandoned = cache.abandonIfUntrusted(synchronize: { Issue.record("no work is pending") })
        #expect(!abandoned && cache.isTrusted && cache.tokens == [11, 22])
    }

    @Test func exactAppendWinsAndAShorterSharedPrefixCannotUseALaterSnapshot() {
        let input = [Int32](repeating: 45, count: 2_951)
        var cache = LlamaPromptCache()
        cache.append(input)
        cache.commit()
        let exact = cache.begin(prompt: input + [67, 68], trim: { _ in false },
                                clear: { Issue.record("cleared a matching append") },
                                rewind: { _ in Issue.record("rewound a matching append"); return 2_048 })
        #expect(exact == input.count)
        cache.commit()
        var cleared = false
        let changed = cache.begin(prompt: Array(input.prefix(1_978)) + [61, 62],
                                  trim: { _ in false }, clear: { cleared = true }, rewind: { _ in 2_048 })
        #expect(changed == 0 && cleared && cache.tokens.isEmpty)
    }

    @Test func keepsOnlyACanonicalPrefixAlreadyDecodedAsAFullLogicalBatch() {
        func cut(_ count: Int, reused: Int = 0, previous: Int? = nil, rolling: Bool = false) -> Int? {
            LlamaRecurrentCheckpoint.swiftBoundary(count: count, reused: reused, previous: previous, rolling: rolling)
        }
        #expect(cut(512) == nil)
        #expect(cut(2_048) == nil)
        #expect(cut(2_049) == 2_048)
        #expect(cut(2_951) == 2_048)
        #expect(cut(4_096) == 2_048)
        #expect(cut(4_097) == 4_096)
        #expect(cut(2_951, rolling: true) == nil)
        #expect(cut(3_104, reused: 2_048, previous: 2_048) == nil)
        #expect(cut(4_775, reused: 2_048, previous: 2_048) == 4_096)
        // Live append can include one-token generation. Never snapshot that
        // state as if it came from a cold prefill, even on a round boundary.
        #expect(cut(6_999, reused: 4_096, previous: 2_048) == nil)
        #expect(cut(6_999, reused: 2_951, previous: 2_048) == nil)
        #expect(cut(6_999, reused: 4_096) == nil)
    }

    @Test(arguments: [true, false])
    func changedReplyReusesOnlyWhenTheNativeRewindSucceeds(_ permitted: Bool) throws {
        let prefix = [Int32](repeating: 17, count: 2_951)
        let position = try #require(LlamaRecurrentCheckpoint.swiftBoundary(
            count: prefix.count, reused: 0, previous: nil, rolling: false))
        var cache = LlamaPromptCache()
        cache.append(prefix + [3, 8, 2])
        cache.commit()
        var cleared = false
        let reused = cache.begin(prompt: prefix + [4, 9, 10, 50], trim: { _ in false },
                                 clear: { cleared = true }) { common in
            #expect(common == prefix.count)
            // The compact QSA ring can independently refuse an old suffix.
            return permitted ? position : nil
        }
        #expect(reused == (permitted ? 2_048 : 0))
        #expect(cleared != permitted)
        #expect(cache.tokens == Array(prefix.prefix(reused)))
    }
}
