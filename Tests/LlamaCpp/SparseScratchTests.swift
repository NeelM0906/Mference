import LlamaCpp
import Metal
import Testing

@Suite(.serialized)
struct SparseScratchTests {
    // Zero queries give the arithmetic mean over exactly the selected rows.
    // Poison all other values and switch the selected set on every query.
    @Test(arguments: [GGML_TYPE_F16, GGML_TYPE_Q8_0, GGML_TYPE_Q4_0])
    func selectedRowsComputeGroupedAttention(_ type: ggml_type) throws {
        llama_backend_init()
        let gpu = try #require(ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_GPU, nil))
        defer { ggml_backend_free(gpu) }
        let ctx = try #require(ggml_init(.init(mem_size: 16 * ggml_tensor_overhead() + ggml_graph_overhead(),
                                              mem_buffer: nil, no_alloc: true)))
        defer { ggml_free(ctx) }
        let q = try #require(ggml_new_tensor_4d(ctx, GGML_TYPE_F32, 256, 32, 16, 1))
        let k = try #require(ggml_new_tensor_4d(ctx, type, 256, 512, 2, 1))
        let v = try #require(ggml_new_tensor_4d(ctx, type, 256, 512, 2, 1))
        let mask = try #require(ggml_new_tensor_4d(ctx, GGML_TYPE_F16, 512, 32, 1, 1))
        let op = try #require(ggml_flash_attn_ext(ctx, q, k, v, mask, 0.0625, 0, 0))
        ggml_flash_attn_ext_set_n_kv_max(op, 3)
        // ggml uses Apple7 SIMD-group matrices here. Hosted Macs expose a
        // virtual GPU that can require CPU execution for the same graph.
        let device = try #require(MTLCreateSystemDefaultDevice())
        let metalRuns = ggml_backend_supports_op(gpu, op)
        try #require(metalRuns == device.supportsFamily(.apple7))
        let cpu = try #require(ggml_backend_cpu_init())
        defer { ggml_backend_free(cpu) }
        let backend = metalRuns ? gpu : cpu
        try #require(ggml_backend_supports_op(backend, op))
        let graph = try #require(ggml_new_graph(ctx))
        ggml_build_forward_expand(graph, op)
        let buffer = try #require(ggml_backend_alloc_ctx_tensors(ctx, backend))
        defer { ggml_backend_buffer_free(buffer) }
        var masks = [Float16](repeating: -.infinity, count: 512 * 32)
        for i in 0..<32 {
            for j in [i, 227, 511] { masks[i * 512 + j] = 0 }
        }
        masks.withUnsafeBytes { ggml_backend_tensor_set(mask, $0.baseAddress, 0, $0.count) }
        let zeros = [Float](repeating: 0, count: 256 * 32 * 16)
        zeros.withUnsafeBytes { ggml_backend_tensor_set(q, $0.baseAddress, 0, $0.count) }
        var values = [Float](repeating: -16, count: 256 * 512 * 2)
        for h in 0..<2 {
            for row in Array(0..<32) + [227, 511] {
                let value = Float((row < 32 ? row % 3 + 1 : 4) + 2 * h)
                let start = (h * 512 + row) * 256
                for i in start..<(start + 256) { values[i] = value }
            }
        }
        var bytes = [UInt8](repeating: 0, count: ggml_nbytes(v))
        let written = bytes.withUnsafeMutableBytes {
            ggml_quantize_chunk(type, values, $0.baseAddress, 0, 1024, 256, nil)
        }
        try #require(written == bytes.count)
        bytes.withUnsafeBytes {
            ggml_backend_tensor_set(v, $0.baseAddress, 0, $0.count)
            ggml_backend_tensor_set(k, $0.baseAddress, 0, $0.count)
        }
        try #require(ggml_backend_graph_compute(backend, graph) == GGML_STATUS_SUCCESS)
        var output = zeros
        output.withUnsafeMutableBytes { ggml_backend_tensor_get(op, $0.baseAddress, 0, $0.count) }
        let quant = String(cString: ggml_type_name(type)).lowercased()
        if metalRuns { logMetalFixture("attention-\(quant)", [output]) }
        let valid = output.indices.allSatisfy { i in
            let query = i / (256 * 16)
            let group = i / (256 * 8) % 2
            let expected = Float(query % 3 + 9) / 3 + Float(2 * group)
            return abs(output[i] - expected) < 0.015
        }
        #expect(valid)
    }

    // Query Metal's size planner without allocating any of the long tensors.
    @Test(arguments: [GGML_TYPE_F16, GGML_TYPE_Q8_0, GGML_TYPE_Q4_0])
    func selectedRowsSkipFullHistoryDequant(_ type: ggml_type) throws {
        llama_backend_init()
        let gpu = try #require(ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_GPU, nil))
        defer { ggml_backend_free(gpu) }
        let buffer = try #require(ggml_backend_get_default_buffer_type(gpu))
        let ctx = try #require(ggml_init(.init(mem_size: 16 * ggml_tensor_overhead(),
                                               mem_buffer: nil, no_alloc: true)))
        defer { ggml_free(ctx) }
        let n: Int64 = 1_048_576
        let q = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, 256, 32, 16, 1)
        let k = ggml_new_tensor_4d(ctx, type, 256, n, 2, 1)
        let v = ggml_new_tensor_4d(ctx, type, 256, n, 2, 1)
        let mask = ggml_new_tensor_4d(ctx, GGML_TYPE_F16, n, 32, 1, 1)
        let op = try #require(ggml_flash_attn_ext(ctx, q, k, v, mask, 0.0625, 0, 0))
        let dense = ggml_backend_buft_get_alloc_size(buffer, op)
        ggml_flash_attn_ext_set_n_kv_max(op, 2_051)
        let sparse = ggml_backend_buft_get_alloc_size(buffer, op)
        #expect(dense - sparse > 1_900 << 20)
        ggml_flash_attn_ext_set_n_kv_max(op, 4_097)
        #expect(ggml_backend_buft_get_alloc_size(buffer, op) == dense)
    }
}
