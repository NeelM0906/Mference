import Foundation
@testable import Mference
@testable import MferenceEngine
import Testing

@Suite struct PrivatePrefixOwnershipTests {
    @Test func exactReuseRequiresTheCurrentOwnerEvenForIdenticalImagesAndSlidingKeys() {
        let a = UUID(), b = UUID()
        var cache = LlamaPromptCache()
        var checkpoint: LlamaRecurrentCheckpoint?
        var mtp = 0
        let ids: [Int32] = [7, -8, -9, 42]
        func use(_ owner: UUID?, expected: Int) {
            cache.useScope(owner, checkpoint: &checkpoint, committedMTP: &mtp)
            var cleared = false
            let hit = cache.begin(prompt: ids, media: [1: "same-image"],
                                  sliding: .init(first: 0, last: 3, window: LlamaKVCapacity.gemmaWindow),
                                  trim: { $0 == 3 }, clear: { cleared = true })
            #expect(hit == expected)
            #expect(cleared == (expected == 0))
            if hit == 0 {
                #expect(cache.mediaHashes.isEmpty)
                cache.append([7])
                cache.appendMedia([-8, -9], hash: "same-image")
            }
            cache.append([42])
            cache.commit()
        }
        use(nil, expected: 0)
        use(nil, expected: 3)
        use(a, expected: 0)
        use(a, expected: 3)
        use(b, expected: 0)
        use(a, expected: 0)
        use(nil, expected: 0)
        use(nil, expected: 3)
    }

    @Test func aTrustedCheckpointRequiresTheSamePrivateOwnerAndACleanFinish() throws {
        let a = UUID(), b = UUID()
        let ids = [Int32](repeating: 7, count: 2_048)
        var cache = LlamaPromptCache()
        var checkpoint: LlamaRecurrentCheckpoint?
        var mtp = 0
        let budget = LiveMemoryBudget(snapshot: {
            LiveMemorySnapshot(physical: 32 << 30, free: 16 << 30, inactive: 0, purgeable: 0, speculative: 0)
        })
        checkpoint = LlamaRecurrentCheckpoint.reserve(limit: 64 << 20, budget: budget)
        try #require(checkpoint != nil)
        cache.useScope(a, checkpoint: &checkpoint, committedMTP: &mtp)
        #expect(checkpoint != nil)
        cache.append(ids + [8])
        cache.commit()
        cache.useScope(a, checkpoint: &checkpoint, committedMTP: &mtp)
        let hit = cache.begin(prompt: ids + [9], trim: { _ in false },
                              clear: { Issue.record("Cleared the correct owner") }, rewind: { $0 })
        #expect(hit == 2_048)
        cache.append([9])
        cache.commit()
        cache.useScope(b, checkpoint: &checkpoint, committedMTP: &mtp)
        #expect(checkpoint == nil && budget.reservedBytes(for: .prefixCache) == 0)
        func cold(_ owner: UUID?) {
            cache.useScope(owner, checkpoint: &checkpoint, committedMTP: &mtp)
            var cleared = false
            let hit = cache.begin(prompt: ids + [10], trim: { _ in true }, clear: { cleared = true },
                                  rewind: { _ in Issue.record("Restored an unowned checkpoint"); return 2_048 })
            #expect(hit == 0 && cleared)
        }
        cold(b)
        cache.append(ids)
        let cancelled = cache.abandonIfUntrusted(synchronize: {})
        #expect(cancelled)
        cold(b)
        cache.append(ids)
        cache.commit()
        cold(nil)
    }

    @Test func draftCarryIsConsumedOnlyInItsOwnScope() {
        let a = UUID(), b = UUID()
        var cache = LlamaPromptCache()
        var checkpoint: LlamaRecurrentCheckpoint?
        var mtp = 33
        cache.useScope(nil, checkpoint: &checkpoint, committedMTP: &mtp)
        #expect(mtp == 33)
        for owner: UUID? in [a, b, nil] {
            cache.useScope(owner, checkpoint: &checkpoint, committedMTP: &mtp)
            #expect(mtp == 0)
            // Plain prompt state is intentionally invalid during MTP.
            cache.invalidate()
            mtp = 44
            cache.useScope(owner, checkpoint: &checkpoint, committedMTP: &mtp)
            #expect(mtp == 44)
        }
        #expect(EngineRequest(messages: [], maximumCompletionTokens: 1).privatePrefixScope == nil)
    }
}
