import LlamaCpp
import Metal
import Testing

@Suite(.serialized)
struct GemmaAttentionTests {
    @Test(arguments: [64, 67])
    func prefillMatchesGenericBitForBit(_ tokens: Int) throws {
        try compare("gemma-global", width: 512, heads: 16, kvHeads: 1, tokens: tokens)
        try compare("gemma-local", width: 256, heads: 16, kvHeads: 8, tokens: tokens)
        try compare("minicpm", width: 128, heads: 32, kvHeads: 2, tokens: tokens)
        // The app's Q8_0 cache is dequantized to head-major F16 before prefill.
        try compare("minicpm-packed", width: 128, heads: 32, kvHeads: 2, tokens: tokens, type: GGML_TYPE_Q8_0)
        try compare("k2", width: 128, heads: 32, kvHeads: 8, tokens: tokens)
        try compare("k2-packed", width: 128, heads: 32, kvHeads: 8, tokens: tokens, type: GGML_TYPE_Q8_0)
    }

    // Exercise both M1 K/V packing layouts with an incomplete query tile.
    // Other devices check the same inputs through their regular path.
    @Test func longPrefillMatchesGenericBitForBit() throws {
        try compare("gemma-global", width: 512, heads: 16, kvHeads: 1, tokens: 259, keys: 3_072, packs: true)
        try compare("gemma-local", width: 256, heads: 16, kvHeads: 8, tokens: 259, keys: 1_536, packs: true)
    }

    /// The short query and short cache each miss one independent packing
    /// threshold. Their immediate eligible neighbor must stage both arrays.
    @Test func lanePackingStartsAtBothLowerBounds() throws {
        try compare("gemma-local-512", width: 256, heads: 16, kvHeads: 8, tokens: 255, keys: 512)
        try compare("gemma-local-448", width: 256, heads: 16, kvHeads: 8, tokens: 256, keys: 448)
        try compare("gemma-local-512", width: 256, heads: 16, kvHeads: 8, tokens: 256, keys: 512, packs: true)
    }

    /// The server interleaves the KV heads. App Q8_0 dequantization
    /// instead emits one complete head at a time. Check both layouts.
    @Test func miniPrefillMatchesGenericBitForBit() throws {
        try compare("minicpm", width: 128, heads: 32, kvHeads: 2, tokens: 259, keys: 3_072, packs: true)
        try compare("minicpm-packed", width: 128, heads: 32, kvHeads: 2, tokens: 259, keys: 3_072, type: GGML_TYPE_Q8_0, packs: true)
    }

    /// K2-Horizon uses 32 query heads and 8 KV heads (d=128). Check both
    /// interleaved F16 and head-major Q8_0 lane packing.
    @Test func k2PrefillMatchesGenericBitForBit() throws {
        try compare("k2", width: 128, heads: 32, kvHeads: 8, tokens: 259, keys: 3_072, packs: true)
        try compare("k2-packed", width: 128, heads: 32, kvHeads: 8, tokens: 259, keys: 3_072, type: GGML_TYPE_Q8_0, packs: true)
    }

    /// Cross both decode reduction thresholds. Each cache length uses a
    /// different number (one, two or four) of SIMD groups per partial sum.
    @Test func singleTokenMatchesGenericBitForBit() throws {
        try compare("gemma-local", width: 256, heads: 16, kvHeads: 8, tokens: 1, keys: 1_536)
        try compare("gemma-global", width: 512, heads: 16, kvHeads: 1, tokens: 1, keys: 3_072)
        try compare("minicpm", width: 128, heads: 32, kvHeads: 2, tokens: 1, keys: 4_160)
        try compare("k2", width: 128, heads: 32, kvHeads: 8, tokens: 1, keys: 4_160)
    }

    /// The app's single-token path reads interleaved Q8_0 rows directly.
    /// Exercise one, two and four SIMD groups per partial sum.
    @Test(arguments: [1_024, 3_072, 4_160])
    func miniQuantizedDecodeMatchesGenericBitForBit(_ keys: Int) throws {
        try compare("minicpm-q8-\(keys)", width: 128, heads: 32, kvHeads: 2,
                    tokens: 1, keys: keys, type: GGML_TYPE_Q8_0)
        try compare("k2-q8-\(keys)", width: 128, heads: 32, kvHeads: 8,
                    tokens: 1, keys: keys, type: GGML_TYPE_Q8_0)
    }

    /// QSA uses sorted sparse mask indices. The 8,256-key case crosses
    /// the Q8_0 staging limit and reads the quantized cache directly.
    @Test func swiftSparsePrefillMatchesGenericBitForBit() throws {
        try compare("swift-f16", width: 256, heads: 16, kvHeads: 2, tokens: 129, keys: 3_072, sparse: true)
        try compare("swift-q8", width: 256, heads: 16, kvHeads: 2, tokens: 259, keys: 3_072,
                    type: GGML_TYPE_Q8_0, sparse: true, packs: true)
        try compare("swift-q8-direct", width: 256, heads: 16, kvHeads: 2, tokens: 129, keys: 8_256,
                    type: GGML_TYPE_Q8_0, sparse: true)
    }

    /// Same inputs, two Q layouts. The graph used by the model permutes
    /// [channels, heads, tokens] to [channels, tokens, heads]. Materializing
    /// that permutation changes only its strides and forces generic attention.
    private func compare(_ name: String, width: Int, heads: Int, kvHeads: Int, tokens: Int,
                         keys: Int = 256, type: ggml_type = GGML_TYPE_F16, sparse: Bool = false,
                         packs: Bool = false) throws {
        let device = try #require(MTLCreateSystemDefaultDevice())
        guard device.supportsFamily(.apple7) else { return }
        llama_backend_init()
        let gpu = try #require(ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_GPU, nil))
        defer { ggml_backend_free(gpu) }
        let ctx = try #require(ggml_init(.init(mem_size: 16 * ggml_tensor_overhead() + ggml_graph_overhead(),
                                              mem_buffer: nil, no_alloc: true)))
        defer { ggml_free(ctx) }

        let scale: Float = width == 128 || sparse ? 1 / Float(width).squareRoot() : 1
        let query = try #require(ggml_new_tensor_4d(ctx, GGML_TYPE_F32, Int64(width), Int64(heads), Int64(tokens), 1))
        let q = try #require(ggml_permute(ctx, query, 0, 2, 1, 3))
        let copy = try #require(ggml_cont(ctx, q))
        try #require(q.pointee.nb.1 == width * heads * 4 && copy.pointee.nb.1 == width * 4)
        let key = try #require(ggml_new_tensor_4d(ctx, type, Int64(width), Int64(kvHeads), Int64(keys), 1))
        let value = try #require(ggml_dup_tensor(ctx, key))
        let k = try #require(ggml_permute(ctx, key, 0, 2, 1, 3))
        let v = try #require(ggml_permute(ctx, value, 0, 2, 1, 3))
        let mask = try #require(ggml_new_tensor_4d(ctx, GGML_TYPE_F16, Int64(keys), Int64(tokens), 1, 1))
        let packed = try #require(ggml_flash_attn_ext(ctx, q, k, v, mask, scale, 0, 0))
        let generic = try #require(ggml_flash_attn_ext(ctx, copy, k, v, mask, scale, 0, 0))
        let graph = try #require(ggml_new_graph(ctx))
        for op in [packed, generic] {
            if sparse { ggml_flash_attn_ext_set_n_kv_max(op, 2_051) }
            try #require(ggml_backend_supports_op(gpu, op))
            ggml_build_forward_expand(graph, op)
        }
        let buffer = try #require(ggml_backend_alloc_ctx_tensors(ctx, gpu))
        defer { ggml_backend_buffer_free(buffer) }

        var seed: UInt32 = 771
        func sample() -> Float {
            seed = seed &* 1_664_525 &+ 1_013_904_223
            return Float(seed >> 8) / 16_777_216 - 0.5
        }
        let queries = (0..<(width * tokens * heads)).map { _ in sample() }
        queries.withUnsafeBytes { ggml_backend_tensor_set(query, $0.baseAddress, 0, $0.count) }
        let count = width * kvHeads * keys
        let values = (0..<count).map { _ in sample() }
        let keyValues = (0..<count).map { _ in sample() }
        for (tensor, data) in [(key, keyValues), (value, values)] {
            var bytes = [UInt8](repeating: 0, count: ggml_nbytes(tensor))
            let written = bytes.withUnsafeMutableBytes {
                ggml_quantize_chunk(type, data, $0.baseAddress, 0, Int64(kvHeads * keys), Int64(width), nil)
            }
            try #require(written == bytes.count)
            bytes.withUnsafeBytes { ggml_backend_tensor_set(tensor, $0.baseAddress, 0, $0.count) }
        }

        // Prefill can reuse the vector partials for K, then V. Bind a test-only
        // tensor inside each op's actual Metal allocation and access it only
        // through ggml. Neither logical output nor its neighbor is extended.
        var probes: [(tensor: UnsafeMutablePointer<ggml_tensor>, packed: Bool)] = []
        if (tokens == 1 || tokens >= 32) && MetalTestDevice.isM1(device.name) {
            // Partial buffer for up to 32 queries × 32 workgroups. In these graphs
            // only dense half K/V or 2,051 sparse indices rounded to 32 follow.
            let partials = min(tokens, 32) * heads * 32 * (width + 2) * MemoryLayout<Float>.stride
            let trailing = sparse ? 2_080 * tokens * MemoryLayout<Int32>.stride : 4 * count
            for op in [packed, generic] {
                let backing = try #require(op.pointee.buffer)
                let base = try #require(ggml_backend_buffer_get_base(backing))
                let data = try #require(op.pointee.data)
                let offset = base.distance(to: data)
                let size = ggml_backend_buffer_get_size(backing)
                let allocation = ggml_backend_buffer_get_alloc_size(backing, op)
                try #require(offset >= 0 && offset <= size && allocation <= size - offset)
                let start = allocation - trailing - partials
                try #require(start >= ggml_nbytes(op) && start.isMultiple(of: 16))
                let probe = try #require(ggml_new_tensor_1d(ctx, GGML_TYPE_F16, Int64(partials / 2)))
                try #require(ggml_backend_buffer_get_alloc_size(backing, probe) == partials)
                try #require(ggml_backend_tensor_alloc(backing, probe, data.advanced(by: start)) == GGML_STATUS_SUCCESS)
                let paired = tokens == 1 && keys >= (type == GGML_TYPE_Q8_0 ? 1_024 : 512) && keys.isMultiple(of: 64)
                probes.append((probe, (packs || paired) && op == packed))
            }
        }
        // The first and last scalar of each matrix keep their positions
        // through both lane packing and the sparse Q8_0 → F16 conversion.
        let endpoints = [(0, keyValues[0]), (count - 1, keyValues[count - 1]),
                         (count, values[0]), (2 * count - 1, values[count - 1])]
        for probe in probes {
            if tokens == 1 {
                try #require(ggml_nbytes(probe.tensor) >= 32)
                ggml_backend_tensor_memset(probe.tensor, 0xff, 16, 16)
                continue
            }
            try #require(4 * count <= ggml_nbytes(probe.tensor))
            for (i, _) in endpoints { ggml_backend_tensor_memset(probe.tensor, 0xff, 4 * (i / 2), 4) }
        }

        // Reuse the graph across a fresh prompt and a cached prefix. The
        // second pass includes a fully masked tile and finite mask penalties.
        var results: [[Float]] = []
        let decode = tokens == 1
        let longCache = keys > 256
        let window = longCache ? 1_024 : 141
        let cached = longCache ? keys - tokens - 13 : 173
        for prefix in decode ? [0, keys - 21, -1] : [0, cached] {
            var masks = [Float16](repeating: -.infinity, count: keys * tokens)
            for row in 0..<tokens {
                // Include a row with zero visible keys in a full or partial tile.
                if prefix < 0 || (!decode && prefix > 0 && row == tokens - 1) { continue }
                for column in 0...(prefix + row) {
                    if prefix > 0 && (64..<128).contains(column) { continue }
                    if sparse && !column.isMultiple(of: (keys + 2_047) / 2_048) { continue }
                    if !sparse && width == 256 && column + window <= prefix + row { continue }
                    let penalized = longCache ? column + 7 == prefix + row : column == row
                    masks[row * keys + column] = prefix > 0 && penalized ? -0.75 : 0
                }
            }
            masks.withUnsafeBytes { ggml_backend_tensor_set(mask, $0.baseAddress, 0, $0.count) }
            try #require(ggml_backend_graph_compute(gpu, graph) == GGML_STATUS_SUCCESS)
            if prefix == 0 {
                for probe in probes {
                    if decode {
                        // Only key zero is visible. Vector 1 is either the next
                        // four V channels of group zero (paired layout) or the
                        // first four channels of empty group one (interleaved).
                        var partial = SIMD4<Float>.zero
                        ggml_backend_tensor_get(probe.tensor, &partial, 16, 16)
                        try #require(values[4..<8].contains { abs($0) > 0.01 })
                        for lane in 0..<4 {
                            let expected = probe.packed ? values[4 + lane] : 0
                            #expect(abs(partial[lane] - expected) < 0.004, "\(name) decode layout mismatch")
                        }
                        continue
                    }
                    for (i, expected) in endpoints {
                        var pair = SIMD2<Float16>.zero
                        ggml_backend_tensor_get(probe.tensor, &pair, 4 * (i / 2), 4)
                        let value = pair[i % 2]
                        if probe.packed {
                            #expect(abs(Float(value) - expected) < 0.004, "\(name) missed packed element \(i)")
                        } else {
                            #expect(value.bitPattern == 0xffff, "\(name) unexpectedly packed element \(i)")
                        }
                    }
                }
            }
            var actual = [Float](repeating: .nan, count: queries.count)
            var reference = actual
            actual.withUnsafeMutableBytes { ggml_backend_tensor_get(packed, $0.baseAddress, 0, $0.count) }
            reference.withUnsafeMutableBytes { ggml_backend_tensor_get(generic, $0.baseAddress, 0, $0.count) }
            let mismatch = actual.indices.first {
                !actual[$0].isFinite || actual[$0].bitPattern != reference[$0].bitPattern
            }
            #expect(mismatch == nil, "\(name) attention differs with \(prefix) cached tokens")
            if prefix == 0 {
                // Exactly one key is visible to token zero, on every head.
                let first = (0..<(width * heads)).allSatisfy { i in
                    let head = (i / width) / (heads / kvHeads)
                    let expected = values[head * width + i % width]
                    return abs(actual[i] - expected) < (type == GGML_TYPE_Q8_0 ? 0.004 : 0.0003)
                }
                #expect(first)
            } else if !decode || prefix < 0 {
                let last = actual.suffix(width * heads).allSatisfy { $0 == 0 }
                #expect(last)
            }
            results.append(actual)
        }
        #expect(results[0] != results[1])
        logMetalFixture("\(name)-\(tokens)", results)
    }
}
