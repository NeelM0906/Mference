import Foundation
import LlamaCpp
import Mference

/// The Quick template removes its thinking header on replay. Its recurrent
/// layers cannot trim that suffix. Retain one state just before the header,
/// sharing attention KV with the live sequence. Never restore after a reset.
struct LlamaRecurrentCheckpoint {
    private(set) var position: Int = 0
    private var bytes: [UInt8] = []
    private let reservation: LiveMemoryBudget.Reservation
    private static let flags = UInt32(LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY)

    static func limit(for descriptor: EngineModelDescriptor, options: EngineLoadOptions) -> Int {
        guard descriptor.product == .quick, case .gguf(let meta) = descriptor.format,
              meta.architecture == "qwen35", !meta.hasMTP, options.promptCacheMode != .off else { return 0 }
        return min(52 << 20, options.promptCacheBytes.resolved())
    }

    /// Budget one slot alongside the model. A pending reservation charges
    /// the governor but allocates no state until a useful prompt arrives.
    static func reserve(limit: Int, loading: Bool = false,
                        budget: LiveMemoryBudget = .shared) -> Self? {
        guard limit > 0 else { return nil }
        if loading {
            // Leave the normal Quick scratch and context allowance free.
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

    mutating func capture(context: OpaquePointer, position: Int) -> Bool {
        self.position = 0
        let count = llama_state_seq_get_size_ext(context, 0, Self.flags)
        guard count > 0, count <= reservation.bytes, LiveMemoryBudget.shared.pressure == .normal,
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
