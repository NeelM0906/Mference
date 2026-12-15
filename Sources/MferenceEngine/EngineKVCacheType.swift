import LlamaCpp

/// Opt-in GGUF attention formats. Index keys and recurrent state retain
/// their original precision. Weight quantization is independent.
public enum EngineKVCacheType: String, Sendable, CaseIterable {
    case f16, q8_0, q4_0

    // A ggml block contains 32 scalars plus one half scale when quantized.
    func bytes(f16Bytes: UInt64) -> UInt64 {
        precondition(f16Bytes.isMultiple(of: 64))
        switch self {
        case .f16: return f16Bytes
        case .q8_0: return f16Bytes / 64 * 34
        case .q4_0: return f16Bytes / 64 * 18
        }
    }

    func apply(target: inout llama_context_params, draft: inout mference_mtp_params) {
        let type: ggml_type
        switch self {
        case .f16: return
        case .q8_0: type = GGML_TYPE_Q8_0
        case .q4_0: type = GGML_TYPE_Q4_0
        }
        target.type_k = type
        target.type_v = type
        target.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED
        draft.kv_type = type
    }
}
