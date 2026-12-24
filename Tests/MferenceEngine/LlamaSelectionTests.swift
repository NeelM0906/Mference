import LlamaCpp
import Mference
import Testing
@testable import MferenceEngine

@Suite("GGUF token selection")
struct LlamaSelectionTests {
    private func sampler(_ size: Int, _ config: GenerationConfig = .init(temperature: 0),
                         suppressed: [Int32] = []) -> LlamaSampler {
        LlamaSampler(config: config, vocabularySize: Int32(size), contextSize: 8192,
                     suppressedTokens: suppressed)
    }

    @Test(arguments: [1, 7, 53, 8_192, 262_144])
    func greedySelectsFirstMaxIncludingTies(_ count: Int) {
        let picker = sampler(count)
        var logits = [Float](repeating: -9, count: count)
        for start in [count - 1, count / 2, 0] {
            logits[start] = -0.0
            logits[count - 1] = 0.0
            let selected = logits.withUnsafeBufferPointer { picker.fastSample(logits: $0) }
            #expect(selected == Int32(start))
        }
    }

    @Test func fallbackPreservesMaskAndPenaltySemantics() {
        let values: [Float] = [1, 2, 2, -3]
        let masked = sampler(4, suppressed: [1])
        let rep = sampler(4, .init(temperature: 0, repetitionPenalty: 1.05))
        let disabled = sampler(4, .init(temperature: 0, repetitionPenalty: 1.05, repeatLastN: 0))
        let frequency = sampler(4, .init(temperature: 0, frequencyPenalty: 0.25))
        let presence = sampler(4, .init(temperature: 0, presencePenalty: -0.8))
        let nucleus = sampler(4, .init(topK: nil, topP: 0.9))
        values.withUnsafeBufferPointer { buffer in
            for picker in [masked, rep, frequency, presence, nucleus] {
                #expect(picker.fastSample(logits: buffer) == nil)
            }
            #expect(disabled.fastSample(logits: buffer) == 1)
            #expect(sampler(4, suppressed: [0, 3]).fastSample(logits: buffer) == 1)
            #expect(sampler(8).fastSample(logits: buffer) == nil)
        }
        for exceptional: [Float] in [[.nan, 3], [10, .infinity], [-.infinity, -.infinity]] {
            let result = exceptional.withUnsafeBufferPointer { sampler(2).fastSample(logits: $0) }
            #expect(result == nil)
        }
    }

    // Use the library's full, original candidate array as the oracle. A
    // different heap insertion order can change seeded picks on tied logits.
    @Test(arguments: [1, 16, 40, 127, 128])
    func seededSelectionMatchesFullVocabulary(_ k: Int) throws {
        let size = 65_537
        let omit: [Int32] = [0, 21, 6_438, 30_000, 65_536]
        let config = GenerationConfig(temperature: 0.8, topK: k, topP: 0.95, minP: 0.05, seed: 2847)
        let picker = sampler(size, config, suppressed: omit)
        let oracle = try #require(llama_sampler_chain_init(llama_sampler_chain_default_params()))
        defer { llama_sampler_free(oracle) }
        llama_sampler_chain_add(oracle, llama_sampler_init_top_k(Int32(k)))
        llama_sampler_chain_add(oracle, llama_sampler_init_top_p(0.95, 1))
        llama_sampler_chain_add(oracle, llama_sampler_init_min_p(0.05, 1))
        llama_sampler_chain_add(oracle, llama_sampler_init_temp(0.8))
        llama_sampler_chain_add(oracle, llama_sampler_init_dist(2847))
        var random: UInt64 = 1
        var scores = [Float](repeating: 0, count: size)
        for step in 0..<12 {
            for i in scores.indices {
                random = random &* 6_364_136_223_846_793_005 &+ 1
                switch step % 4 {
                case 0: scores[i] = Float(random >> 58)
                case 1: scores[i] = Float(random >> 35) * 1e-8
                case 2: scores[i] = Float(i % 2_317) * 0.01
                default: scores[i] = -4
                }
            }
            for i in omit { scores[Int(i)] = 200 }
            scores[65_535] = scores[13]
            var data = scores.indices.map { llama_token_data(id: Int32($0), logit: scores[$0], p: 0) }
            for i in omit { data[Int(i)].logit = -.infinity }
            let expected = data.withUnsafeMutableBufferPointer { p in
                var cur = llama_token_data_array(data: p.baseAddress, size: p.count, selected: -1, sorted: false)
                llama_sampler_apply(oracle, &cur)
                return cur.data[Int(cur.selected)].id
            }
            llama_sampler_accept(oracle, expected)
            let actual = scores.withUnsafeBufferPointer { picker.fastSample(logits: $0) }
            #expect(actual == expected)
        }
    }
}
