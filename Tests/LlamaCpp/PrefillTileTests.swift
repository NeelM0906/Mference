import CryptoKit
import Foundation
import LlamaCpp
import Metal
import Testing

/// The isolated packaging check compares these synthetic outputs across
/// fresh processes loading either kernel sources or compiled libraries.
func logMetalFixture(_ name: String, _ matrices: [[Float]]) {
    var hash = SHA256()
    for matrix in matrices { matrix.withUnsafeBytes { hash.update(bufferPointer: $0) } }
    let digest = hash.finalize().map { String(format: "%02x", $0) }.joined()
    print("MF_METAL_RESULT \(name) \(digest)")
}

@Suite("Metal prefill projections", .serialized)
struct PrefillTileTests {
    @Test func onlyEligibleProjectionsReserveOneBoundedHalfBuffer() throws {
        llama_backend_init()
        let gpu = try #require(ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_GPU, nil))
        defer { ggml_backend_free(gpu) }
        let metal = try #require(ggml_backend_get_default_buffer_type(gpu))
        let cpu = try #require(ggml_backend_cpu_buffer_type())
        let device = try #require(MTLCreateSystemDefaultDevice())
        let eligible = device.supportsFamily(.apple7) &&
            ["Apple M1", "Apple M2", "Apple M3", "Apple M4"].contains { device.name == $0 || device.name.hasPrefix($0 + " ") }
        let ctx = try #require(ggml_init(.init(mem_size: 128 * ggml_tensor_overhead(), mem_buffer: nil, no_alloc: true)))
        defer { ggml_free(ctx) }
        func check(_ type: ggml_type = GGML_TYPE_Q4_K, k: Int64 = 256, rows: Int64 = 1_024,
                   tokens: Int64 = 256, batches: Int64 = 1, precision: ggml_prec? = nil,
                   staged: Bool) throws {
            let a = try #require(ggml_new_tensor_3d(ctx, type, k, rows, batches))
            let b = try #require(ggml_new_tensor_3d(ctx, GGML_TYPE_F32, k, tokens, batches))
            let op = try #require(ggml_mul_mat(ctx, a, b))
            if let precision { try #require(ggml_prec_set_src(op, precision, 1)) }
            let bytes = ggml_nbytes(op)
            let expected = eligible && staged ? (bytes + 31) / 32 * 32 + 2 * Int(k * tokens) : bytes
            #expect(ggml_backend_buft_get_alloc_size(metal, op) == expected)
            #expect(ggml_backend_buft_get_alloc_size(cpu, op) == bytes)
        }
        try check(staged: true)
        try check(GGML_TYPE_Q5_K, rows: 2_051, tokens: 303, staged: true)
        try check(GGML_TYPE_Q6_K, k: 16_384, tokens: 1_024, staged: true)
        try check(GGML_TYPE_Q8_0, staged: false)
        try check(tokens: 1, staged: false)
        try check(tokens: 255, staged: false)
        try check(rows: 1_023, staged: false)
        try check(batches: 2, staged: false)
        try check(precision: GGML_PREC_F32, staged: false)
        try check(precision: GGML_PREC_BF16, staged: false)
        try check(precision: GGML_PREC_F16, staged: true)
        try check(k: 16_640, tokens: 1_024, staged: false)

        // A view can have the right shape but incompatible pitch or base
        // alignment for the vectorized load.
        let base = try #require(ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 512, 256))
        let weight = try #require(ggml_new_tensor_2d(ctx, GGML_TYPE_Q4_K, 256, 1_024))
        for (pitch, offset) in [(2_048, 0), (1_024, 4)] {
            let view = try #require(ggml_view_2d(ctx, base, 256, 256, pitch, offset))
            let projection = try #require(ggml_mul_mat(ctx, weight, view))
            #expect(ggml_backend_buft_get_alloc_size(metal, projection) == ggml_nbytes(projection))
        }
    }

    @Test func graphAllocatorReusesScratchAcrossLayers() throws {
        llama_backend_init()
        let gpu = try #require(ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_GPU, nil))
        defer { ggml_backend_free(gpu) }
        let metal = try #require(ggml_backend_get_default_buffer_type(gpu))
        func bytes(_ layers: Int) throws -> Int {
            let ctx = try #require(ggml_init(.init(
                mem_size: (layers + 4) * ggml_tensor_overhead() + ggml_graph_overhead(),
                mem_buffer: nil, no_alloc: true)))
            defer { ggml_free(ctx) }
            // Share the same synthetic weight so only activation storage varies.
            let w = try #require(ggml_new_tensor_2d(ctx, GGML_TYPE_Q4_K, 1_024, 1_024))
            var x = try #require(ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 1_024, 512))
            ggml_set_input(w)
            ggml_set_input(x)
            for _ in 0..<layers { x = try #require(ggml_mul_mat(ctx, w, x)) }
            ggml_set_output(x)
            let graph = try #require(ggml_new_graph(ctx))
            ggml_build_forward_expand(graph, x)
            let allocator = try #require(ggml_gallocr_new(metal))
            defer { ggml_gallocr_free(allocator) }
            try #require(ggml_gallocr_reserve(allocator, graph))
            let reserved = ggml_gallocr_get_buffer_size(allocator, 0)
            try #require(ggml_gallocr_alloc_graph(allocator, graph))
            #expect(ggml_gallocr_get_buffer_size(allocator, 0) == reserved)
            return reserved
        }
        let short = try bytes(4)
        let long = try bytes(48)
        #expect(short > 0)
        #expect(long == short)
    }

    /// An independent reference uses the original F32 kernel on slices that
    /// cannot stage or choose a 64-row tile. Split only the output rows, so
    /// all dot products operate on the same quantized blocks in the same order.
    @Test(arguments: [GGML_TYPE_Q4_K, GGML_TYPE_Q5_K, GGML_TYPE_Q6_K])
    func stagedPairsMatchNarrowProjectionsBitForBit(_ type: ggml_type) throws {
        llama_backend_init()
        let gpu = try #require(ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_GPU, nil))
        defer { ggml_backend_free(gpu) }
        let device = try #require(MTLCreateSystemDefaultDevice())
        guard device.supportsFamily(.apple7) else { return }
        var seed: UInt32 = 709
        func sample() -> Float {
            seed = seed &* 1_664_525 &+ 1_013_904_223
            return Float(seed >> 8) / 8_388_608 - 1
        }
        for (width, rows, tokens) in [(512, 1_024, 256), (256, 2_051, 303)] {
            let rowBytes = ggml_row_size(type, Int64(width))
            var weights = [UInt8](repeating: 0, count: rowBytes * rows * 2)
            let values = (0..<(width * rows * 2)).map { _ in sample() }
            let written = weights.withUnsafeMutableBytes {
                ggml_quantize_chunk(type, values, $0.baseAddress, 0, Int64(rows * 2), Int64(width), nil)
            }
            try #require(written == weights.count)
            let inputs = (0..<2).map { _ in (0..<(width * tokens)).map { _ in sample() } }

            // Two projections share a source. Reuse the graph with changed
            // data to detect stale conversions and stray scratch writes.
            func project(_ slice: Range<Int>) throws -> [[Float]] {
                let ctx = try #require(ggml_init(.init(mem_size: 12 * ggml_tensor_overhead() + ggml_graph_overhead(),
                                                       mem_buffer: nil, no_alloc: true)))
                defer { ggml_free(ctx) }
                let input = try #require(ggml_new_tensor_2d(ctx, GGML_TYPE_F32, Int64(width), Int64(tokens)))
                let graph = try #require(ggml_new_graph(ctx))
                let pairs = try (0..<2).map { _ in
                    let weight = try #require(ggml_new_tensor_2d(ctx, type, Int64(width), Int64(slice.count)))
                    let projection = try #require(ggml_mul_mat(ctx, weight, input))
                    try #require(ggml_backend_supports_op(gpu, projection))
                    ggml_build_forward_expand(graph, projection)
                    return (weight, projection)
                }
                let buffer = try #require(ggml_backend_alloc_ctx_tensors(ctx, gpu))
                defer { ggml_backend_buffer_free(buffer) }
                for (i, pair) in pairs.enumerated() {
                    let offset = rowBytes * (rows * i + slice.lowerBound)
                    weights.withUnsafeBytes {
                        ggml_backend_tensor_set(pair.0, $0.baseAddress!.advanced(by: offset), 0, rowBytes * slice.count)
                    }
                }
                var results: [[Float]] = []
                for data in inputs {
                    data.withUnsafeBytes { ggml_backend_tensor_set(input, $0.baseAddress, 0, $0.count) }
                    try #require(ggml_backend_graph_compute(gpu, graph) == GGML_STATUS_SUCCESS)
                    for pair in pairs {
                        var output = [Float](repeating: .nan, count: tokens * slice.count)
                        output.withUnsafeMutableBytes { ggml_backend_tensor_get(pair.1, $0.baseAddress, 0, $0.count) }
                        results.append(output)
                    }
                }
                return results
            }
            let full = try project(0..<rows)
            try #require(full.count == 4)
            #expect(full[0] != full[1] && full[0] != full[2])
            let quant = String(cString: ggml_type_name(type)).lowercased()
            logMetalFixture("prefill-\(quant)-\(rows)-\(tokens)", full)
            for start in stride(from: 0, to: rows, by: 768) {
                let slice = start..<min(start + 768, rows)
                let narrow = try project(slice)
                for (expected, actual) in zip(narrow, full) {
                    let exact = expected.indices.allSatisfy { i in
                        let j = (i / slice.count) * rows + start + i % slice.count
                        return expected[i].isFinite && expected[i].bitPattern == actual[j].bitPattern
                    }
                    #expect(exact, "Projection mismatch on rows \(slice), \(tokens) tokens")
                }
            }
        }
    }
}
