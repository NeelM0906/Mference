import Accelerate
import Foundation
import LlamaCpp
import Mference

/// A llama.cpp sampler chain built from a `GenerationConfig`, in the order
/// llama.cpp's own `common_sampler` uses (penalties, top-k, top-p, min-p,
/// temperature, then the final pick), so a request samples as it would
/// through `llama-server` with the same settings. Temperature 0 picks the
/// argmax (`llama_sampler_init_greedy`), as `common_sampler` does.
///
/// Samplers llama.cpp includes by default but that are neutral at their
/// defaults (DRY, top-n-sigma, typical-p, XTC) are left out; they change
/// nothing when disabled.
final class LlamaSampler: @unchecked Sendable {
    private var chain: UnsafeMutablePointer<llama_sampler>?
    private let fastVocabularySize: Int
    private let suppressedTokens: [Int32]
    private let leadingK: Int
    private var candidates: [llama_token_data] = []

    /// The seed used when the request gives none, as llama.cpp's
    /// `LLAMA_DEFAULT_SEED` does: a fresh random one per request.
    static func resolvedSeed(_ seed: UInt64?) -> UInt32 {
        seed.map { UInt32(truncatingIfNeeded: $0) } ?? UInt32.random(in: 0..<UInt32.max)
    }

    /// `contextSize` stands in for a `repeatLastN` of -1 ("all history"),
    /// as llama.cpp's own argument parsing maps `--repeat-last-n -1`.
    /// `suppressedTokens` are masked out first, as `common_sampler` does with
    /// the GGUF's suppress list.
    init(config: GenerationConfig, vocabularySize: Int32, contextSize: Int32,
         suppressedTokens: [Int32] = []) {
        var params = llama_sampler_chain_default_params()
        params.no_perf = true
        let chain = llama_sampler_chain_init(params)!
        if !suppressedTokens.isEmpty {
            let biases = suppressedTokens.map { llama_logit_bias(token: $0, bias: -Float.infinity) }
            llama_sampler_chain_add(chain, llama_sampler_init_logit_bias(
                vocabularySize, Int32(biases.count), biases))
        }
        let penalised = config.repeatLastN != 0
            && (config.repetitionPenalty != 1 || config.presencePenalty != 0 || config.frequencyPenalty != 0)
        self.suppressedTokens = suppressedTokens
        let k = config.topK ?? 0
        leadingK = config.temperature > 0 && (1...128).contains(k)
            && vocabularySize >= 16_384 && suppressedTokens.count <= 128 ? k : 0
        fastVocabularySize = !penalised && (config.temperature <= 0 || leadingK > 0) ? Int(vocabularySize) : 0
        if penalised {
            // No more history than the context can exist, so a larger window
            // penalises the same tokens; clamping also keeps the Int32
            // conversion from trapping and llama.cpp from sizing its history
            // buffer by the request.
            let window = config.repeatLastN < 0
                ? contextSize : Int32(min(config.repeatLastN, Int(contextSize)))
            llama_sampler_chain_add(chain, llama_sampler_init_penalties(
                vocabularySize, window, config.repetitionPenalty,
                config.frequencyPenalty, config.presencePenalty))
        }
        if config.temperature <= 0 {
            llama_sampler_chain_add(chain, llama_sampler_init_greedy())
        } else {
            if let topK = config.topK, topK > 0 {
                // Top-k at or above the vocabulary keeps every token.
                llama_sampler_chain_add(chain, llama_sampler_init_top_k(
                    Int32(min(topK, Int(vocabularySize)))))
            }
            if let topP = config.topP, topP < 1 {
                llama_sampler_chain_add(chain, llama_sampler_init_top_p(topP, 1))
            }
            if config.minP > 0 {
                llama_sampler_chain_add(chain, llama_sampler_init_min_p(config.minP, 1))
            }
            llama_sampler_chain_add(chain, llama_sampler_init_temp(config.temperature))
            llama_sampler_chain_add(chain, llama_sampler_init_dist(Self.resolvedSeed(config.seed)))
        }
        self.chain = chain
    }

    /// The same settings for llama.cpp's `common_sampler`, which the MTP loop
    /// verifies drafts with (same order and neutral thresholds as above).
    static func mtpSampling(_ config: GenerationConfig, contextSize: Int32) -> mference_mtp_sampling {
        var sampling = mference_mtp_default_sampling()
        sampling.temp = config.temperature
        sampling.top_k = config.topK.map { Int32(min($0, Int(Int32.max))) } ?? 0
        sampling.top_p = config.topP ?? 1
        sampling.min_p = config.minP
        let penalised = config.repeatLastN != 0
            && (config.repetitionPenalty != 1 || config.presencePenalty != 0 || config.frequencyPenalty != 0)
        sampling.penalty_last_n = penalised
            ? (config.repeatLastN < 0 ? contextSize : Int32(min(config.repeatLastN, Int(contextSize)))) : 0
        sampling.penalty_repeat = config.repetitionPenalty
        sampling.penalty_freq = config.frequencyPenalty
        sampling.penalty_present = config.presencePenalty
        sampling.seed = resolvedSeed(config.seed)
        return sampling
    }

    /// Samples from the logits of output `index` of the last decode, and
    /// records the token for the penalty window.
    func sample(context: OpaquePointer, index: Int32 = -1) -> Int32 {
        if fastVocabularySize > 0,
           llama_get_sampled_token_ith(context, index) == LLAMA_TOKEN_NULL,
           llama_get_sampled_probs_ith(context, index) == nil,
           llama_get_sampled_logits_ith(context, index) == nil,
           let logits = llama_get_logits_ith(context, index),
           let selected = fastSample(logits: .init(start: logits, count: fastVocabularySize)) {
            return selected
        }
        return llama_sampler_sample(chain, context, index)
    }

    /// A nil return leaves the chain untouched. vDSP returns the first
    /// maximum, matching llama.cpp's strict greater-than comparison.
    func fastSample(logits: UnsafeBufferPointer<Float>) -> Int32? {
        guard logits.count == fastVocabularySize, let first = logits.baseAddress,
              !logits.isEmpty, !first.pointee.isNaN else { return nil }
        if leadingK > 0 { return sampleTopK(logits, first: first) }
        var score: Float = 0
        var index: vDSP_Length = 0
        vDSP_maxvi(first, 1, &score, &index, vDSP_Length(logits.count))
        guard score.isFinite, index < logits.count else { return nil }
        let winner = Int32(index)
        guard !suppressedTokens.contains(winner) else { return nil }
        accept(winner)
        return winner
    }

    // The vendored top-k uses std::partial_sort for k <= 128. Preserve
    // every candidate in a prefix, then discard only scores too small
    // to enter its heap. The order of every heap insertion, including
    // ties, stays the same. Use the original chain to sample and accept.
    private func sampleTopK(_ logits: UnsafeBufferPointer<Float>, first: UnsafePointer<Float>) -> Int32? {
        let groups = leadingK + suppressedTokens.count
        let block = 8192 / groups
        let prefix = block * groups
        // At least one score in each disjoint block reaches this floor.
        // Even if every masked token were a different block's maximum,
        // at least k qualifying logits remain in the prefix.
        var floor = Float.infinity
        for group in 0..<groups {
            var peak: Float = 0
            vDSP_maxv(first + group * block, 1, &peak, vDSP_Length(block))
            floor = min(floor, peak)
        }
        guard floor.isFinite else { return nil }
        candidates.removeAll(keepingCapacity: true)
        candidates.reserveCapacity(prefix * 2)
        for i in logits.indices {
            let score = logits[i]
            guard score.isFinite else { return nil }
            if i < prefix || score >= floor {
                candidates.append(llama_token_data(id: Int32(i), logit: score, p: 0))
            }
        }
        let chosen = candidates.withUnsafeMutableBufferPointer { rows in
            var view = llama_token_data_array(data: rows.baseAddress, size: rows.count, selected: -1, sorted: false)
            llama_sampler_apply(chain, &view)
            return view.data[Int(view.selected)].id
        }
        accept(chosen)
        return chosen
    }

    /// Feeds prompt tokens to the penalty window without sampling, as
    /// `common_sampler` does for the prompt.
    func accept(_ token: Int32) {
        llama_sampler_accept(chain, token)
    }

    deinit {
        if let chain { llama_sampler_free(chain) }
    }
}
