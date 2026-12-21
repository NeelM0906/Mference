import LlamaCpp
import Metal
import Testing

/// Exercise the quantized operators independently of model files. The routed
/// projection has reduced dimensions but keeps the 256-way top-eight router.
@Suite(.serialized)
struct SwiftQwenProjectionTests {
    // In both formats the first half is the scale. Every other bit pattern
    // encodes legal lookup indices, signs and sub-block scales. A power-of-two
    // scale makes a one-hot projection exact even through half arithmetic.
    private func fixture(_ type: ggml_type, count: Int) throws -> ([UInt8], [Float]) {
        let traits = try #require(ggml_get_type_traits(type))
        let convert = try #require(traits.pointee.to_float)
        let strideBytes = traits.pointee.type_size
        let size = ggml_row_size(type, Int64(count))
        var seed: UInt32 = 123
        var bytes = (0..<size).map { _ in
            seed = seed &* 1_664_525 &+ 1_013_904_223
            return UInt8(seed >> 24)
        }
        let scale = Float16(1.0 / 32).bitPattern
        for i in stride(from: 0, to: size, by: strideBytes) {
            bytes[i] = UInt8(truncatingIfNeeded: scale)
            bytes[i + 1] = UInt8(scale >> 8)
        }
        var reference = [Float](repeating: .nan, count: count)
        bytes.withUnsafeBytes { raw in
            reference.withUnsafeMutableBufferPointer { values in
                convert(raw.baseAddress, values.baseAddress, Int64(count))
            }
        }
        return (bytes, reference)
    }

    @Test(arguments: [1, 257])
    func iq2SelectedExpertsMatchReferenceColumns(_ tokens: Int) throws {
        let device = try #require(MTLCreateSystemDefaultDevice())
        guard device.supportsFamily(.apple7) else { return }
        llama_backend_init()
        let gpu = try #require(ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_GPU, nil))
        defer { ggml_backend_free(gpu) }
        let ctx = try #require(ggml_init(.init(mem_size: 8 * ggml_tensor_overhead() + ggml_graph_overhead(),
                                              mem_buffer: nil, no_alloc: true)))
        defer { ggml_free(ctx) }
        let width = 256, rows = 64, experts = 256, selected = 8
        let w = try #require(ggml_new_tensor_3d(ctx, GGML_TYPE_IQ2_S, Int64(width), Int64(rows), Int64(experts)))
        let x = try #require(ggml_new_tensor_3d(ctx, GGML_TYPE_F32, Int64(width), 1, Int64(tokens)))
        let ids = try #require(ggml_new_tensor_2d(ctx, GGML_TYPE_I32, Int64(selected), Int64(tokens)))
        let y = try #require(ggml_mul_mat_id(ctx, w, x, ids))
        try #require(ggml_backend_supports_op(gpu, y))
        let graph = try #require(ggml_new_graph(ctx))
        ggml_build_forward_expand(graph, y)
        let buffer = try #require(ggml_backend_alloc_ctx_tensors(ctx, gpu))
        defer { ggml_backend_buffer_free(buffer) }

        let (weights, reference) = try fixture(GGML_TYPE_IQ2_S, count: width * rows * experts)
        func column(_ token: Int) -> Int { (17 * token + 5) % width }
        var inputs = [Float](repeating: 0, count: width * tokens)
        var routes = [Int32]()
        for token in 0..<tokens {
            inputs[token * width + column(token)] = 1
            for slot in 0..<selected { routes.append(Int32((13 * token + 29 * slot) % experts)) }
        }
        weights.withUnsafeBytes { ggml_backend_tensor_set(w, $0.baseAddress, 0, $0.count) }
        inputs.withUnsafeBytes { ggml_backend_tensor_set(x, $0.baseAddress, 0, $0.count) }
        routes.withUnsafeBytes { ggml_backend_tensor_set(ids, $0.baseAddress, 0, $0.count) }
        try #require(ggml_backend_graph_compute(gpu, graph) == GGML_STATUS_SUCCESS)
        var result = [Float](repeating: .nan, count: rows * selected * tokens)
        result.withUnsafeMutableBytes { ggml_backend_tensor_get(y, $0.baseAddress, 0, $0.count) }
        logMetalFixture("routed-iq2_s-\(tokens)", [result])
        let mismatch = result.indices.first { i in
            let route = i / rows
            let row = Int(routes[route]) * rows + i % rows
            return result[i] != reference[row * width + column(route / selected)]
        }
        #expect(mismatch == nil)
    }

    @Test func iq4TableGathersRepeatedAndBoundaryRowsOnCPU() throws {
        llama_backend_init()
        let cpu = try #require(ggml_backend_cpu_init())
        defer { ggml_backend_free(cpu) }
        let ctx = try #require(ggml_init(.init(mem_size: 8 * ggml_tensor_overhead() + ggml_graph_overhead(),
                                              mem_buffer: nil, no_alloc: true)))
        defer { ggml_free(ctx) }
        let width = 128, rows = 1_027
        let indices: [Int32] = [0, 1_026, 228, 227, 113, 0, 512, 228, 8, 90, 18, 76, 127, 128, 129, 1_026]
        let table = try #require(ggml_new_tensor_2d(ctx, GGML_TYPE_IQ4_NL, Int64(width), Int64(rows)))
        let ids = try #require(ggml_new_tensor_1d(ctx, GGML_TYPE_I32, Int64(indices.count)))
        let op = try #require(ggml_get_rows(ctx, table, ids))
        try #require(ggml_backend_supports_op(cpu, op))
        let graph = try #require(ggml_new_graph(ctx))
        ggml_build_forward_expand(graph, op)
        let buffer = try #require(ggml_backend_alloc_ctx_tensors(ctx, cpu))
        defer { ggml_backend_buffer_free(buffer) }
        let (bytes, reference) = try fixture(GGML_TYPE_IQ4_NL, count: width * rows)
        bytes.withUnsafeBytes { ggml_backend_tensor_set(table, $0.baseAddress, 0, $0.count) }
        indices.withUnsafeBytes { ggml_backend_tensor_set(ids, $0.baseAddress, 0, $0.count) }
        try #require(ggml_backend_graph_compute(cpu, graph) == GGML_STATUS_SUCCESS)
        var result = [Float](repeating: .nan, count: width * indices.count)
        result.withUnsafeMutableBytes { ggml_backend_tensor_get(op, $0.baseAddress, 0, $0.count) }
        logMetalFixture("table-iq4_nl", [result])
        let mismatch = result.indices.first { i in
            result[i] != reference[Int(indices[i / width]) * width + i % width]
        }
        #expect(mismatch == nil)
    }
}
