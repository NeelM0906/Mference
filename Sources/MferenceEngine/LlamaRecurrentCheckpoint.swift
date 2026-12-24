import Foundation
import LlamaCpp
import Mference

/// Keep one recurrent state to recover a common text prefix when formatting
/// a prior answer changes its tokens. Attention KV stays in the live sequence.
/// Never restore after a reset.
struct LlamaRecurrentCheckpoint {
    private(set) var position: Int = 0
    private var bytes: [UInt8] = []
    private let reservation: LiveMemoryBudget.Reservation
    private static let flags = UInt32(LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY)

    static func limit(for descriptor: EngineModelDescriptor, options: EngineLoadOptions) -> Int {
        guard case .gguf(let meta) = descriptor.format, options.promptCacheMode != .off else { return 0 }
        let budget = options.promptCacheBytes.resolved()
        if descriptor.product == .swiftQwen4 {
            // 30 GDN and convolution states plus the n-gram convolution take
            // just over 63 MiB in F32. Capture also checks the actual size.
            // A live draft keeps its own synchronized checkpoint.
            let cap = 64 << 20
            guard meta.architecture == "qwen4exp", meta.hasMTP, options.draftDecoding == .off,
                  LlamaKVCapacity.residentBase(.swiftQwen4, installBytes: descriptor.sizeBytes) != nil,
                  budget >= cap else { return 0 }
            return cap
        }
        guard descriptor.product == .quick, meta.architecture == "qwen35", !meta.hasMTP else { return 0 }
        return min(52 << 20, budget)
    }

    /// Budget one slot alongside the model. A pending reservation charges
    /// the governor but allocates no state until a useful prompt arrives.
    static func reserve(limit: Int, loading: Bool = false,
                        budget: LiveMemoryBudget = .shared) -> Self? {
        guard limit > 0 else { return nil }
        if loading {
            // Keep the startup allowance free for context and scratch.
            guard budget.grantableBytes(basis: .includingFileCache) >= UInt64(limit) + (1536 << 20)
                else { return nil }
        }
        guard let reservation = budget.reserve(
            UInt64(limit), for: .prefixCache, basis: .includingFileCache) else { return nil }
        return Self(reservation: reservation)
    }

    /// Reserve within the FP16 startup envelope. The context is either
    /// charged as pending during growth or already in live usage at startup.
    static func initialSlot(limit: Int, savings: UInt64,
                            budget: LiveMemoryBudget = .shared) -> Self? {
        guard limit > 0, limit <= 52 << 20,
              let grant = budget.reserveInitialContext(UInt64(limit), baseline: savings, mappedGGUF: true)
            else { return nil }
        return Self(reservation: grant)
    }

    /// Never split a short prefill or replace a useful document checkpoint
    /// just to save a few more tokens on a short follow-up.
    static func boundary(in prompt: [Int32], think: Int32?, after: Int) -> Int? {
        guard let think, prompt.count >= 512,
              let end = prompt.suffix(16).lastIndex(of: think),
              end - after >= 256 else { return nil }
        return end
    }

    /// An existing logical batch end keeps cold and replay prefill shapes
    /// identical. An exact append may include single-token decode states, so
    /// only advance the checkpoint after a cold start or a matching rewind.
    static func swiftBoundary(count: Int, reused: Int, previous: Int?, rolling: Bool) -> Int? {
        let batch = LlamaBackend.logicalBatch
        guard !rolling, count > batch, reused == 0 || reused == previous else { return nil }
        let cut = (count - 1) / batch * batch
        return cut > reused ? cut : nil
    }

    mutating func capture(context: OpaquePointer, position: Int) -> Bool {
        self.position = 0
        let count = llama_state_seq_get_size_ext(context, 0, Self.flags)
        guard count > 0, count <= reservation.bytes, LiveMemoryBudget.shared.pressure == .normal,
              LlamaKVCapacity.pressureIsNormal(),
              bytes.isEmpty || bytes.count == count else { return false }
        if bytes.isEmpty { bytes = [UInt8](repeating: 0, count: count) }
        let written = bytes.withUnsafeMutableBufferPointer {
            llama_state_seq_get_data_ext(context, $0.baseAddress, count, 0, Self.flags)
        }
        guard written == count else { return false }
        reservation.commit()
        self.position = position
        return true
    }

    func restore(context: OpaquePointer) -> Bool {
        guard position > 0, bytes.count == llama_state_seq_get_size_ext(context, 0, Self.flags)
            else { return false }
        let restored = bytes.withUnsafeBufferPointer {
            llama_state_seq_set_data_ext(context, $0.baseAddress, $0.count, 0, Self.flags)
        }
        guard restored == bytes.count else { return false }
        let memory = llama_get_memory(context)
        return llama_memory_seq_rm(memory, 0, llama_pos(position), -1)
            && llama_memory_seq_pos_max(memory, 0) == llama_pos(position - 1)
    }
}
