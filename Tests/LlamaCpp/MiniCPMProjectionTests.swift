import LlamaCpp
import Metal
import Testing

@Suite(.serialized)
struct MiniCPMProjectionTests {
    @Test func stagedInputFitsOnlyTheSupportedTokenRange() throws {
        llama_backend_init()
        let gpu = try #require(ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_GPU, nil))
        defer { ggml_backend_free(gpu) }
        let metal = try #require(ggml_backend_get_default_buffer_type(gpu))
        let cpu = try #require(ggml_backend_cpu_buffer_type())
        let device = try #require(MTLCreateSystemDefaultDevice())
        let eligible = device.supportsFamily(.apple7) &&
            ["Apple M1", "Apple M2", "Apple M3", "Apple M4"].contains { device.name == $0 || device.name.hasPrefix($0 + " ") }
        let ctx = try #require(ggml_init(.init(mem_size: 192 * ggml_tensor_overhead(), mem_buffer: nil, no_alloc: true)))
        defer { ggml_free(ctx) }
        func check(_ tokens: Int, down: Bool, type: ggml_type = GGML_TYPE_Q4_K,
                   top: Int = 16, experts: Int = 160, staged: Bool, precision: ggml_prec? = nil) throws {
            let k: Int64 = down ? 512 : 2048
            let w = try #require(ggml_new_tensor_3d(ctx, type, k, down ? 2048 : 512, Int64(experts)))
            let x = try #require(ggml_new_tensor_3d(ctx, GGML_TYPE_F32, k, down ? Int64(top) : 1, Int64(tokens)))
            let ids = try #require(ggml_new_tensor_2d(ctx, GGML_TYPE_I32, Int64(top), Int64(tokens)))
            let op = try #require(ggml_mul_mat_id(ctx, w, x, ids))
            if let precision { try #require(ggml_prec_set_src(op, precision, 1)) }
            let rows = tokens * top
            let tiles = min(rows, (rows + 31) / 32 + min(rows, experts) - 1)
            let bytes = ggml_nbytes(op)
            let mapped = bytes + 4 * (1 + 3 * tiles + rows + experts)
            let scratch = Int(ggml_nelements(x)) * 2
            let expected = eligible && staged ? (mapped + 15) / 16 * 16 + scratch : mapped
            #expect(ggml_backend_buft_get_alloc_size(metal, op) == expected)
            #expect(ggml_backend_buft_get_alloc_size(cpu, op) == bytes)
        }
        for down in [true, false] {
            try check(511, down: down, staged: false)
            try check(512, down: down, staged: true)
            try check(879, down: down, staged: true)
            try check(2048, down: down, staged: true)
            try check(2049, down: down, staged: false)
            try check(1024, down: down, type: GGML_TYPE_Q6_K, staged: false)

            let format = down ? GGML_TYPE_IQ3_S : GGML_TYPE_IQ2_S
            let short = device.name == "Apple M1 Max"
            try check(31, down: down, type: format, top: 8, experts: 256, staged: false)
            try check(32, down: down, type: format, top: 8, experts: 256, staged: short)
            try check(32, down: down, type: GGML_TYPE_IQ3_XXS, top: 8, experts: 256, staged: short)
            try check(63, down: down, type: format, top: 8, experts: 256, staged: false, precision: GGML_PREC_F32)
            try check(127, down: down, type: format, top: 8, experts: 256, staged: short)
            try check(128, down: down, type: format, top: 8, experts: 256, staged: true)
            try check(512, down: down, type: format, top: 8, experts: 256, staged: true)
            try check(513, down: down, type: format, top: 8, experts: 256, staged: false)
            try check(391, down: down, type: GGML_TYPE_IQ3_XXS, top: 8, experts: 256, staged: true)
            try check(512, down: !down, type: format, top: 8, experts: 256, staged: false)
            try check(512, down: down, type: format, top: 4, experts: 256, staged: false)
            try check(512, down: down, type: format, top: 8, experts: 257, staged: false)
        }
    }

    @Test(arguments: [1, 31, 59, 129, 512])
    func routedProjectionsMatchGeneric(_ tokens: Int) throws {
        let device = try #require(MTLCreateSystemDefaultDevice())
        guard device.supportsFamily(.apple7) else { return }
        llama_backend_init()
        let gpu = try #require(ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_GPU, nil))
        defer { ggml_backend_free(gpu) }
        let types: [ggml_type]
        switch tokens {
        case 512: types = [GGML_TYPE_Q4_K] // Staged MiniCPM5 64- and 32-route tiles.
        case 59: types = [GGML_TYPE_Q4_K] // Full and short tiles in one dispatch.
        case 129: types = [GGML_TYPE_Q4_K, GGML_TYPE_Q6_K] // Histogram with a partial final group.
        default: types = [GGML_TYPE_Q4_K, GGML_TYPE_Q5_K, GGML_TYPE_Q6_K, GGML_TYPE_Q8_0]
        }
        for type in types {
            // The pinned MiniCPM5 uses Q5_K only in down projections.
            if type != GGML_TYPE_Q5_K {
                try project(gpu, type: type, tokens: tokens, down: false)
            }
            try project(gpu, type: type, tokens: tokens, down: true)
        }
    }

    // The single-token decode and sparse prefill boundaries. The fixture
    // includes duplicate experts, an ignored ID and the largest valid ID.
    @Test(arguments: [1, 2, 31, 128, 384, 385, 513])
    func swiftIQ2BoundariesMatchGeneric(_ tokens: Int) throws {
        let device = try #require(MTLCreateSystemDefaultDevice())
        guard device.supportsFamily(.apple7) else { return }
        llama_backend_init()
        let gpu = try #require(ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_GPU, nil))
        defer { ggml_backend_free(gpu) }
        try project(gpu, type: GGML_TYPE_IQ2_S, tokens: tokens, down: false)
    }

    @Test(arguments: [32, 127, 257, 512])
    func swiftProjectionsMatchGeneric(_ tokens: Int) throws {
        let device = try #require(MTLCreateSystemDefaultDevice())
        guard device.supportsFamily(.apple7) else { return }
        llama_backend_init()
        let gpu = try #require(ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_GPU, nil))
        defer { ggml_backend_free(gpu) }
        for down in [false, true] {
            try project(gpu, type: down ? GGML_TYPE_IQ3_S : GGML_TYPE_IQ2_S, tokens: tokens, down: down)
            try project(gpu, type: GGML_TYPE_IQ3_XXS, tokens: tokens, down: down)
        }
    }

    private func project(_ gpu: ggml_backend_t, type: ggml_type, tokens: Int, down: Bool) throws {
        let width = down ? 512 : 2048, rows = down ? 2048 : 512
        let swift = [GGML_TYPE_IQ2_S, GGML_TYPE_IQ3_XXS, GGML_TYPE_IQ3_S].contains(type)
        let experts = swift ? 256 : 160, selected = swift ? 8 : 16, streams = down ? selected : 1
        let ctx = try #require(ggml_init(.init(mem_size: 10 * ggml_tensor_overhead() + ggml_graph_overhead(),
                                              mem_buffer: nil, no_alloc: true)))
        defer { ggml_free(ctx) }

        // One extra, never-selected expert forces generic dispatch without
        // duplicating the weights. Both paths read precisely the same bytes.
        let all = try #require(ggml_new_tensor_3d(ctx, type, Int64(width), Int64(rows), Int64(experts + 1)))
        let w = try #require(ggml_view_3d(ctx, all, Int64(width), Int64(rows), Int64(experts),
                                        all.pointee.nb.1, all.pointee.nb.2, 0))
        try #require(ggml_is_contiguous(w))
        let x = try #require(ggml_new_tensor_3d(ctx, GGML_TYPE_F32, Int64(width), Int64(streams), Int64(tokens)))
        let pitch = tokens == 1 ? selected : experts
        let ranking = try #require(ggml_new_tensor_2d(ctx, GGML_TYPE_I32, Int64(pitch), Int64(tokens)))
        let ids = try #require(ggml_view_2d(ctx, ranking, Int64(selected), Int64(tokens), ranking.pointee.nb.1, 0))
        let packed = try #require(ggml_mul_mat_id(ctx, w, x, ids))
        let generic = try #require(ggml_mul_mat_id(ctx, all, x, ids))
        let graph = try #require(ggml_new_graph(ctx))
        for op in [packed, generic] {
            try #require(ggml_backend_supports_op(gpu, op))
            ggml_build_forward_expand(graph, op)
        }
        let buffer = try #require(ggml_backend_alloc_ctx_tensors(ctx, gpu))
        defer { ggml_backend_buffer_free(buffer) }

        var seed: UInt32 = 731
        func next() -> UInt32 {
            seed = seed &* 1_664_525 &+ 1_013_904_223
            return seed
        }
        // Preserve random quant bits and finite half scales. Q6_K stores
        // its scale last, Q8_0 first, and Q4_K and Q5_K start with two.
        let strideBytes = ggml_row_size(type, ggml_blck_size(type))
        let quant: String
        switch type {
        case GGML_TYPE_Q4_K: quant = ""
        case GGML_TYPE_Q5_K: quant = "q5-"
        case GGML_TYPE_Q6_K: quant = "q6-"
        case GGML_TYPE_Q8_0: quant = "q8-"
        case GGML_TYPE_IQ2_S: quant = "iq2-s-"
        case GGML_TYPE_IQ3_S: quant = "iq3-s-"
        case GGML_TYPE_IQ3_XXS: quant = "iq3-xxs-"
        default: preconditionFailure("unexpected routed projection")
        }
        var bytes = (0..<all.pointee.nb.2).map { _ in UInt8(next() >> 24) }
        for offset in stride(from: 0, to: bytes.count, by: strideBytes) {
            if type == GGML_TYPE_Q6_K {
                bytes[offset + strideBytes - 1] = 0x0c
            } else {
                bytes[offset + 1] = 0x14
                if !swift && type != GGML_TYPE_Q8_0 { bytes[offset + 3] = 0x20 }
            }
        }
        for expert in 0...experts {
            for offset in stride(from: 0, to: bytes.count, by: strideBytes) {
                bytes[offset + 4] = UInt8(truncatingIfNeeded: expert)
            }
            bytes.withUnsafeBytes { ggml_backend_tensor_set(all, $0.baseAddress, expert * $0.count, $0.count) }
        }
        let inputs = (0..<(width * streams * tokens)).map { _ in Float(next() >> 8) / 16_777_216 - 0.5 }
        let reserved = tokens >= 512 ? 8 : 4
        var routes = [Int32](repeating: 0, count: pitch * tokens)
        for t in 0..<tokens {
            let base = t * pitch
            for slot in 0..<selected {
                let code = t * 13 + slot * 29
                routes[base + slot] = Int32(tokens < 32 ? code % experts : reserved + code % (experts - reserved - 1))
            }
            if tokens >= 512 {
                // One entry, then 31/32/33, 63/64/65 and 66. The last expert
                // below receives duplicates even on the same token.
                let ends = [1, 32, 64, 97, 160, 224, 289, 355]
                if let e = ends.firstIndex(where: { t < $0 }) {
                    routes[base] = Int32(e)
                }
            } else if tokens >= 32 {
                // Reserve experts 0...3 for both sides of the eight-entry
                // tile boundary, a singleton and one full 32-entry tile.
                switch t {
                case 0..<8: routes[base] = 0
                case 8..<17: routes[base] = 1
                case 17: routes[base] = 2
                case 18..<50: routes[base] = 3
                default: break
                }
            }
            routes[base + 1] = Int32(experts - 1)
            routes[base + 2] = Int32(experts - 1)
            routes[base + 7] = -1
            if tokens > 1 && t == tokens - 1 {
                for slot in 0..<selected { routes[base + slot] = -1 }
            }
        }
        inputs.withUnsafeBytes { ggml_backend_tensor_set(x, $0.baseAddress, 0, $0.count) }
        routes.withUnsafeBytes { ggml_backend_tensor_set(ranking, $0.baseAddress, 0, $0.count) }
        // A skipped slot must be explicitly zeroed, even in a reused buffer.
        for op in [packed, generic] {
            ggml_backend_tensor_memset(op, 0xff, 0, ggml_nbytes(op))
        }
        try #require(ggml_backend_graph_compute(gpu, graph) == GGML_STATUS_SUCCESS)

        func result(_ op: UnsafeMutablePointer<ggml_tensor>) -> [Float] {
            var values = [Float](repeating: .nan, count: tokens * selected * rows)
            values.withUnsafeMutableBytes { ggml_backend_tensor_get(op, $0.baseAddress, 0, $0.count) }
            return values
        }
        let actual = result(packed), expected = result(generic)
        let mismatch = actual.indices.first { i in
            let route = i / rows
            let expert = routes[(route / selected) * pitch + route % selected]
            return !actual[i].isFinite || actual[i].bitPattern != expected[i].bitPattern ||
                (expert == -1 && actual[i] != 0)
        }
        let direction = down ? "down" : "up"
        let family = swift ? "swift" : "mini"
        let name = "routed-\(family)-\(quant)\(direction)-\(tokens)"
        #expect(mismatch == nil, "First differing or unwritten output in \(name)")
        #expect(actual.contains { $0 != 0 }, "No active projection in \(name)")
        logMetalFixture(name, [actual])
    }
}
