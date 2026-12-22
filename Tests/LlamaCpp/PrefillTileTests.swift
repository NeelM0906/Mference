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

@Suite("Metal dense projections", .serialized)
struct PrefillTileTests {
    @Test func onlyEligibleProjectionsReserveBoundedHalfScratch() throws {
        llama_backend_init()
        let gpu = try #require(ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_GPU, nil))
        defer { ggml_backend_free(gpu) }
        let metal = try #require(ggml_backend_get_default_buffer_type(gpu))
        let cpu = try #require(ggml_backend_cpu_buffer_type())
        let device = try #require(MTLCreateSystemDefaultDevice())
        let eligible = device.supportsFamily(.apple7) &&
            ["Apple M1", "Apple M2", "Apple M3", "Apple M4"].contains { device.name == $0 || device.name.hasPrefix($0 + " ") }
        let ctx = try #require(ggml_init(.init(mem_size: 256 * ggml_tensor_overhead(), mem_buffer: nil, no_alloc: true)))
        defer { ggml_free(ctx) }
        func check(_ type: ggml_type = GGML_TYPE_Q4_K, k: Int64 = 256, rows: Int64 = 1_024,
                   tokens: Int64 = 256, batches: Int64 = 1, precision: ggml_prec? = nil,
                   staged: Bool, expanded: Bool = false) throws {
            let a = try #require(ggml_new_tensor_3d(ctx, type, k, rows, batches))
            let b = try #require(ggml_new_tensor_3d(ctx, GGML_TYPE_F32, k, tokens, batches))
            let op = try #require(ggml_mul_mat(ctx, a, b))
            if let precision { try #require(ggml_prec_set_src(op, precision, 1)) }
            let bytes = ggml_nbytes(op)
            let workingSet = device.recommendedMaxWorkingSetSize
            let canExpand = eligible && expanded && workingSet >= 8 << 30 &&
                (workingSet >= 20 << 30 || k * rows * 2 <= 32 << 20)
            let columns = (canExpand || (tokens < 256 && staged)) ? (tokens + 63) / 64 * 64 : tokens
            let scratch = Int(k * (columns + (canExpand ? rows : 0))) * 2
            let hasScratch = eligible && staged && (type != GGML_TYPE_Q8_0 || canExpand)
            let expected = hasScratch ? (bytes + 31) / 32 * 32 + scratch : bytes
            #expect(ggml_backend_buft_get_alloc_size(metal, op) == expected)
            #expect(ggml_backend_buft_get_alloc_size(cpu, op) == bytes)
        }
        try check(staged: true)
        try check(GGML_TYPE_Q5_K, rows: 2_051, tokens: 303, staged: true)
        try check(GGML_TYPE_Q6_K, k: 16_384, tokens: 1_024, staged: true)
        try check(GGML_TYPE_Q8_0, staged: false)
        // Short Gemma projections need only packed activation rows through
        // 64 tokens. Longer prompts may expand the weights within the same cap.
        let shortGemma = eligible && device.recommendedMaxWorkingSetSize >= 8 << 30
        let shortPacked = shortGemma && device.recommendedMaxWorkingSetSize >= 20 << 30
        let narrow = shortGemma && device.name == "Apple M1 Max"
        try check(k: 3_840, rows: 15_360, tokens: 16, staged: false)
        try check(k: 3_840, rows: 15_360, tokens: 17, staged: narrow)
        try check(k: 3_840, rows: 15_360, tokens: 32, staged: narrow)
        try check(GGML_TYPE_Q6_K, k: 3_840, rows: 15_360, tokens: 24, staged: false)
        try check(k: 3_840, rows: 4_096, tokens: 24, staged: false)
        try check(k: 15_360, rows: 3_840, tokens: 16, staged: false)
        try check(k: 15_360, rows: 3_840, tokens: 17, staged: narrow)
        try check(GGML_TYPE_Q6_K, k: 15_360, rows: 3_840, tokens: 32, staged: narrow)
        try check(k: 3_840, rows: 2_048, tokens: 16, staged: false)
        try check(k: 3_840, rows: 2_048, tokens: 17, staged: narrow)
        try check(GGML_TYPE_Q6_K, k: 3_840, rows: 2_048, tokens: 64, staged: narrow)
        try check(k: 3_840, rows: 2_048, tokens: 24, precision: GGML_PREC_F32, staged: false)
        try check(k: 3_840, rows: 2_048, tokens: 24, batches: 2, staged: false)
        try check(k: 3_840, rows: 15_360, tokens: 33, staged: shortGemma)
        try check(k: 3_840, rows: 15_360, tokens: 61, staged: shortGemma)
        try check(k: 3_840, rows: 4_096, tokens: 61, staged: shortGemma)
        try check(k: 3_840, rows: 2_048, tokens: 61, staged: narrow)
        try check(k: 3_840, rows: 8_192, tokens: 61, staged: false)
        try check(k: 3_840, rows: 2_048, tokens: 65, staged: shortGemma, expanded: true)
        try check(k: 8_192, rows: 3_840, tokens: 255, staged: shortPacked, expanded: true)
        try check(k: 4_096, rows: 3_840, tokens: 128, staged: shortGemma, expanded: true)
        try check(GGML_TYPE_Q6_K, k: 3_840, rows: 4_096, tokens: 65, staged: false)
        try check(GGML_TYPE_Q6_K, k: 3_840, rows: 2_048, tokens: 110, staged: shortGemma, expanded: true)

        try check(k: 15_360, rows: 3_840, tokens: 64, staged: shortGemma)
        try check(GGML_TYPE_Q6_K, k: 15_360, rows: 3_840, tokens: 61, staged: shortGemma)
        try check(k: 3_840, rows: 15_360, tokens: 65, staged: shortPacked, expanded: true)
        try check(GGML_TYPE_Q6_K, k: 15_360, rows: 3_840, tokens: 255, staged: shortPacked, expanded: true)
        try check(k: 3_840, rows: 15_360, tokens: 61, precision: GGML_PREC_F32, staged: false)
        try check(k: 3_840, rows: 15_360, tokens: 61, batches: 2, staged: false)
        try check(GGML_TYPE_Q6_K, k: 3_840, rows: 15_360, tokens: 61, staged: false)
        try check(GGML_TYPE_Q5_K, k: 15_360, rows: 3_840, tokens: 61, staged: false)
        try check(k: 3_840, rows: 15_296, tokens: 61, staged: false)
        try check(k: 3_840, rows: 15_360, tokens: 512, staged: true, expanded: true)
        try check(GGML_TYPE_Q6_K, k: 15_360, rows: 3_840, tokens: 512, staged: true, expanded: true)
        try check(GGML_TYPE_Q5_K, k: 3_840, rows: 2_048, tokens: 512, staged: true)
        try check(k: 2_048, rows: 12_288, tokens: 512, staged: true, expanded: true)
        try check(k: 2_048, rows: 12_288, tokens: 513, staged: true)
        try check(GGML_TYPE_Q6_K, k: 2_048, rows: 8_192, tokens: 451, staged: true, expanded: true)
        try check(GGML_TYPE_Q6_K, k: 256, rows: 8_192, tokens: 257, staged: true, expanded: true)
        try check(GGML_TYPE_Q6_K, k: 4_096, rows: 2_048, tokens: 512, staged: true, expanded: true)
        try check(GGML_TYPE_Q6_K, k: 2_048, rows: 12_288, tokens: 512, staged: true)
        try check(k: 3_840, rows: 15_360, tokens: 511, staged: true, expanded: true)
        try check(k: 3_840, rows: 4_096, tokens: 320, staged: true, expanded: true)
        try check(k: 3_840, rows: 4_096, tokens: 256, staged: true, expanded: true)
        try check(k: 3_840, rows: 4_096, tokens: 319, staged: true, expanded: true)
        try check(k: 3_840, rows: 4_096, tokens: 513, staged: true, expanded: true)
        try check(k: 15_360, rows: 3_840, tokens: 1_024, staged: true, expanded: true)
        try check(k: 3_840, rows: 4_096, tokens: 1_025, staged: true)
        try check(GGML_TYPE_Q8_0, k: 2_048, rows: 4_096, tokens: 511, staged: false)
        try check(GGML_TYPE_Q8_0, k: 2_048, rows: 4_096, tokens: 513, staged: true, expanded: true)
        try check(GGML_TYPE_Q8_0, k: 4_096, rows: 2_048, tokens: 2_048, staged: true, expanded: true)
        try check(GGML_TYPE_Q8_0, k: 8_192, rows: 2_048, tokens: 2_047, staged: true, expanded: true)
        try check(GGML_TYPE_Q8_0, k: 512, rows: 2_048, tokens: 767, staged: false)
        try check(GGML_TYPE_Q8_0, k: 512, rows: 2_048, tokens: 768, staged: true, expanded: true)
        try check(GGML_TYPE_Q8_0, k: 512, rows: 2_048, tokens: 2_049, staged: false)
        try check(GGML_TYPE_Q8_0, k: 2_048, rows: 512, tokens: 1_024, staged: false)
        try check(k: 3_840, rows: 15_360, tokens: 512, batches: 2, staged: false)
        try check(k: 3_840, rows: 15_360, tokens: 512, precision: GGML_PREC_F32, staged: false)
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
        try compareProjections(type, shapes: [(512, 1_024, 256), (256, 2_051, 303)])
    }

    @Test(arguments: [GGML_TYPE_Q4_K, GGML_TYPE_Q6_K])
    func expandedWeightsMatchDirectProjections(_ type: ggml_type) throws {
        let tokens = type == GGML_TYPE_Q4_K ? 512 : 451
        try compareProjections(type, shapes: [(3_840, 2_048, tokens)])
    }

    /// Force final strips with one, two, three and four populated SIMD fragments.
    @Test func partialStripsWriteOnlyLogicalRows() throws {
        try compareProjections(GGML_TYPE_Q4_K, shapes: [(3_840, 2_048, 327), (3_840, 2_048, 276)])
        try compareProjections(GGML_TYPE_Q6_K, shapes: [(3_840, 2_048, 513), (3_840, 2_048, 315)])
        try compareProjections(GGML_TYPE_Q8_0, shapes: [
            (512, 2_048, 769), (2_048, 4_096, 879), (2_048, 4_096, 513),
        ])
    }

    @Test func gemmaNarrowPrefillMatchesGenericSlices() throws {
        try compareProjections(GGML_TYPE_Q4_K, shapes: [
            (3_840, 15_360, 17), (15_360, 3_840, 31), (3_840, 2_048, 41),
        ])
        try compareProjections(GGML_TYPE_Q6_K, shapes: [
            (15_360, 3_840, 32), (3_840, 2_048, 17), (3_840, 2_048, 64),
        ])
    }

    @Test func gemmaShortPrefillMatchesGenericSlices() throws {
        try compareProjections(GGML_TYPE_Q4_K, shapes: [
            (3_840, 15_360, 61), (15_360, 3_840, 33), (3_840, 15_360, 65),
            (3_840, 4_096, 61), (4_096, 3_840, 110),
        ])
        try compareProjections(GGML_TYPE_Q6_K, shapes: [
            (15_360, 3_840, 61), (15_360, 3_840, 145), (3_840, 2_048, 127),
        ])
    }

    // The M1 Max local K/V kernel needs seven fragments for 49–56 tokens.
    // Exercise both its partial and complete final eight-row stores.
    @Test func gemmaLocalSevenFragmentsMatchGenericSlices() throws {
        try compareProjections(GGML_TYPE_Q4_K, shapes: [(3_840, 2_048, 49)])
        try compareProjections(GGML_TYPE_Q6_K, shapes: [(3_840, 2_048, 56)])
    }

    /// A Q6_K row at K=3,840 has 3,150 bytes. Moving by one row is a
    /// valid tensor view but breaks the packed path's 16-byte alignment.
    @Test func offsetViewsUseCompatibleLoads() throws {
        // A Swift-Qwen4 HC row is 210 bytes. A one-row offset must
        // still agree with independent generic decode slices.
        try compareProjections(GGML_TYPE_Q6_K, shapes: [(256, 8_192, 1)], offsetWeight: true)
        try compareProjections(GGML_TYPE_Q6_K, shapes: [(3_840, 2_048, 259)], offsetWeight: true)
        try compareProjections(GGML_TYPE_Q4_K, shapes: [(3_840, 2_048, 259)], offsetInput: true)
    }

    /// Single-token Gemma projections use vector loads. The row slices go
    /// through the generic kernel, including a final 512-row slice.
    @Test(arguments: [GGML_TYPE_Q4_K, GGML_TYPE_Q6_K])
    func gemmaDecodeMatchesGenericBitForBit(_ type: ggml_type) throws {
        try compareProjections(type, shapes: [(3_840, 2_048, 1)])
    }

    @Test func miniCPMDecodeMatchesGenericBitForBit() throws {
        try compareProjections(GGML_TYPE_Q8_0, shapes: [(2_048, 4_096, 1), (512, 2_048, 1)])
    }

    @Test func swiftQwenProjectionsMatchGenericSlices() throws {
        try compareProjections(GGML_TYPE_Q5_K, shapes: [(512, 2_048, 1)], identifyWidth: true)
        for tokens in [1, 257] {
            try compareProjections(GGML_TYPE_Q4_K, shapes: [(2_048, 12_288, tokens)], identifyWidth: true)
            try compareProjections(GGML_TYPE_Q6_K, shapes: [
                (2_048, 8_192, tokens), (4_096, 2_048, tokens), (256, 8_192, tokens),
            ], identifyWidth: true)
        }
    }

    private func compareProjections(_ type: ggml_type, shapes: [(Int, Int, Int)],
                                    offsetWeight: Bool = false, offsetInput: Bool = false, identifyWidth: Bool = false) throws {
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
        for (width, rows, tokens) in shapes {
            let rowBytes = ggml_row_size(type, Int64(width))
            var weights = [UInt8](repeating: 0, count: rowBytes * rows * 2)
            // Quantize a bank of real blocks, then vary each row's packed
            // payload. Avoid constructing a second full-size FP32 model
            // for every shape. The scales and zero points remain intact.
            let bank = min(128, rows * 2)
            let values = (0..<(width * bank)).map { _ in sample() }
            let written = weights.withUnsafeMutableBytes {
                ggml_quantize_chunk(type, values, $0.baseAddress, 0, Int64(bank), Int64(width), nil)
            }
            try #require(written == rowBytes * bank)
            let blockBytes = try #require(ggml_get_type_traits(type)).pointee.type_size
            try #require(blockBytes > 24)
            weights.withUnsafeMutableBytes { raw in
                guard let base = raw.baseAddress else { return }
                for row in bank..<(rows * 2) {
                    let dst = base.advanced(by: row * rowBytes)
                    dst.copyMemory(from: base.advanced(by: (row % bank) * rowBytes), byteCount: rowBytes)
                    for offset in stride(from: 0, to: rowBytes, by: blockBytes) {
                        seed = seed &* 1_664_525 &+ 1_013_904_223
                        // Byte offsets 20...23 contain quantized values
                        // in Q4_K, Q5_K, Q6_K and Q8_0.
                        var bits = seed
                        withUnsafeBytes(of: &bits) { source in
                            dst.advanced(by: offset + 20).copyMemory(from: source.baseAddress!, byteCount: 4)
                        }
                    }
                }
            }
            let inputs = (0..<2).map { _ in (0..<(width * tokens)).map { _ in sample() } }

            // Two projections share a source. Reuse the graph with changed
            // data to detect stale conversions and stray scratch writes.
            func project(_ slice: Range<Int>) throws -> [[Float]] {
                let ctx = try #require(ggml_init(.init(mem_size: 12 * ggml_tensor_overhead() + ggml_graph_overhead(),
                                                       mem_buffer: nil, no_alloc: true)))
                defer { ggml_free(ctx) }
                let input: UnsafeMutablePointer<ggml_tensor>
                if offsetInput && slice.count == rows {
                    let base = try #require(ggml_new_tensor_1d(ctx, GGML_TYPE_F32, Int64(width * tokens + 1)))
                    input = try #require(ggml_view_2d(ctx, base, Int64(width), Int64(tokens), width * 4, 4))
                } else {
                    input = try #require(ggml_new_tensor_2d(ctx, GGML_TYPE_F32, Int64(width), Int64(tokens)))
                }
                let graph = try #require(ggml_new_graph(ctx))
                let pairs = try (0..<2).map { _ in
                    let weight: UnsafeMutablePointer<ggml_tensor>
                    if offsetWeight && slice.count == rows {
                        let base = try #require(ggml_new_tensor_2d(ctx, type, Int64(width), Int64(rows + 1)))
                        weight = try #require(ggml_view_2d(ctx, base, Int64(width), Int64(rows), rowBytes, rowBytes))
                    } else {
                        weight = try #require(ggml_new_tensor_2d(ctx, type, Int64(width), Int64(slice.count)))
                    }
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
            let phase = tokens == 1 ? "decode" : "prefill"
            let prefix = identifyWidth ? "swift-\(width)-" : ""
            logMetalFixture("\(prefix)\(phase)-\(quant)-\(rows)-\(tokens)", full)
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
