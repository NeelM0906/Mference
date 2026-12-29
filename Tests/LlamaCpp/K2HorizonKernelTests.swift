import Foundation
import LlamaCpp
import Metal
import Testing

@Suite(.serialized)
struct K2HorizonKernelTests {
    /// Exercises K2-Horizon's specialized Q5_K (nr1/nr4/nr8) and Q6_K (nr2/nr4)
    /// decode kernels and Q5_K prefill pack/short kernels against CPU reference.
    @Test(arguments: [
        (GGML_TYPE_Q5_K, 2560, 1024, 1),   // attn_k/v -> _k2_nr1
        (GGML_TYPE_Q5_K, 4096, 2560, 1),   // attn_o   -> _k2_nr4
        (GGML_TYPE_Q5_K, 2560, 4096, 1),   // attn_q   -> _k2_nr8
        (GGML_TYPE_Q6_K, 2560, 1024, 1),    // attn_v   -> _k2_nr2
        (GGML_TYPE_Q6_K, 10240, 2560, 1),   // ffn_down -> _k2_nr4
        (GGML_TYPE_Q5_K, 2560, 1024, 32),   // short prefill -> short_8_q5_K
        (GGML_TYPE_Q5_K, 2560, 10240, 32),  // short prefill -> short_q5_K
        (GGML_TYPE_Q6_K, 2560, 10240, 32),  // short prefill -> short_down_q6_K (never q4_K)
        (GGML_TYPE_Q5_K, 2560, 4096, 128),  // staged prefill -> pack_q5_K
    ])
    func k2ProjectionsMatchCPU(_ type: ggml_type, _ k: Int, _ rows: Int, _ tokens: Int) throws {
        let device = try #require(MTLCreateSystemDefaultDevice())
        guard device.supportsFamily(.apple7) else { return }
        llama_backend_init()
        let gpu = try #require(ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_GPU, nil))
        defer { ggml_backend_free(gpu) }
        let cpu = try #require(ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, nil))
        defer { ggml_backend_free(cpu) }

        var rng: UInt64 = UInt64(k ^ (rows << 3) ^ (tokens << 7) ^ 0x9e3779b9)
        func nextFloat() -> Float {
            rng = rng &* 6364136223846793005 &+ 1442695040888963407
            let u = Float((rng >> 40) & 0xFFFFFF) / Float(0x1000000)
            return (u - 0.5) * 0.5
        }

        let f32Weights = (0 ..< (k * rows)).map { _ in nextFloat() }
        let qBytes = Int(ggml_row_size(type, Int64(k))) * rows
        var qWeights = [UInt8](repeating: 0, count: qBytes)
        f32Weights.withUnsafeBufferPointer { src in
            qWeights.withUnsafeMutableBytes { dst in
                _ = ggml_quantize_chunk(type, src.baseAddress, dst.baseAddress, 0, Int64(rows), Int64(k), nil)
            }
        }
        let inputs = (0 ..< (k * tokens)).map { _ in nextFloat() }

        func run(on backend: ggml_backend_t) throws -> [Float] {
            let ctx = try #require(ggml_init(.init(
                mem_size: 8 * ggml_tensor_overhead() + ggml_graph_overhead(),
                mem_buffer: nil, no_alloc: true
            )))
            defer { ggml_free(ctx) }
            let w = try #require(ggml_new_tensor_2d(ctx, type, Int64(k), Int64(rows)))
            let x = try #require(ggml_new_tensor_2d(ctx, GGML_TYPE_F32, Int64(k), Int64(tokens)))
            let y = try #require(ggml_mul_mat(ctx, w, x))
            let gf = try #require(ggml_new_graph(ctx))
            ggml_build_forward_expand(gf, y)
            let buf = try #require(ggml_backend_alloc_ctx_tensors(ctx, backend))
            defer { ggml_backend_buffer_free(buf) }
            qWeights.withUnsafeBytes { ggml_backend_tensor_set(w, $0.baseAddress, 0, qBytes) }
            inputs.withUnsafeBytes { ggml_backend_tensor_set(x, $0.baseAddress, 0, inputs.count * 4) }
            #expect(ggml_backend_graph_compute(backend, gf) == GGML_STATUS_SUCCESS)
            var out = [Float](repeating: 0, count: rows * tokens)
            let outBytes = out.count * 4; out.withUnsafeMutableBytes { ggml_backend_tensor_get(y, $0.baseAddress, 0, outBytes) }
            return out
        }

        let expected = try run(on: cpu)
        let actual = try run(on: gpu)
        var maxAbs: Float = 0
        var maxRef: Float = 1e-6
        for i in 0 ..< expected.count {
            maxAbs = max(maxAbs, abs(actual[i] - expected[i]))
            maxRef = max(maxRef, abs(expected[i]))
        }
        #expect(maxAbs / maxRef < 2e-2, "maxAbs=\(maxAbs) maxRef=\(maxRef) for type=\(type.rawValue) k=\(k) rows=\(rows) tokens=\(tokens)")
    }
}
