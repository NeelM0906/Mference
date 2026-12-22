import Foundation
import LlamaCpp
import Metal
import Testing

/// Exercise the quantized operators independently of model files. The routed
/// projection has reduced dimensions but keeps the 256-way top-eight router.
@Suite(.serialized)
struct SwiftQwenProjectionTests {
    // In these formats the first half is the scale. Every other bit pattern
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

    @Test(arguments: [GGML_TYPE_IQ2_S, GGML_TYPE_IQ3_S, GGML_TYPE_IQ3_XXS], [1, 257])
    func selectedExpertsMatchReferenceColumns(_ type: ggml_type, _ tokens: Int) throws {
        let device = try #require(MTLCreateSystemDefaultDevice())
        guard device.supportsFamily(.apple7) else { return }
        llama_backend_init()
        let gpu = try #require(ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_GPU, nil))
        defer { ggml_backend_free(gpu) }
        let ctx = try #require(ggml_init(.init(mem_size: 8 * ggml_tensor_overhead() + ggml_graph_overhead(),
                                              mem_buffer: nil, no_alloc: true)))
        defer { ggml_free(ctx) }
        let width = 256, rows = 64, experts = 256, selected = 8
        let w = try #require(ggml_new_tensor_3d(ctx, type, Int64(width), Int64(rows), Int64(experts)))
        let x = try #require(ggml_new_tensor_3d(ctx, GGML_TYPE_F32, Int64(width), 1, Int64(tokens)))
        let ids = try #require(ggml_new_tensor_2d(ctx, GGML_TYPE_I32, Int64(selected), Int64(tokens)))
        let y = try #require(ggml_mul_mat_id(ctx, w, x, ids))
        try #require(ggml_backend_supports_op(gpu, y))
        let graph = try #require(ggml_new_graph(ctx))
        ggml_build_forward_expand(graph, y)
        let buffer = try #require(ggml_backend_alloc_ctx_tensors(ctx, gpu))
        defer { ggml_backend_buffer_free(buffer) }

        let (weights, reference) = try fixture(type, count: width * rows * experts)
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
        let typeName = String(cString: ggml_type_name(type)).lowercased()
        logMetalFixture("routed-\(typeName)-\(tokens)", [result])
        let mismatch = result.indices.first { i in
            let route = i / rows
            let row = Int(routes[route]) * rows + i % rows
            return result[i] != reference[row * width + column(route / selected)]
        }
        #expect(mismatch == nil)
    }

    /// HC down uses the first 256 rows for SiLU and the final four for
    /// scatter. Marking the raw projection as an output forces the reference.
    @Test func hcDownPreservesBothOutputs() throws {
        let device = try #require(MTLCreateSystemDefaultDevice())
        guard device.supportsFamily(.apple7) else { return }
        llama_backend_init()
        let gpu = try #require(ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_GPU, nil))
        defer { ggml_backend_free(gpu) }
        let supported = (device.name == "Apple M1" || device.name.hasPrefix("Apple M1 ")) &&
            ProcessInfo.processInfo.environment["GGML_METAL_FUSION_DISABLE"] == nil
        let (weights, _) = try fixture(GGML_TYPE_Q8_0, count: 8_192 * 260)
        var seed: UInt32 = 873
        let input = (0..<8_192).map { _ -> Float in
            seed = seed &* 1_664_525 &+ 1_013_904_223
            return (Float(seed >> 8) / 16_777_216 - 0.5) * 0.125
        }

        func run(_ reference: Bool) throws -> [[Float]] {
            let ctx = try #require(ggml_init(.init(mem_size: 16 * ggml_tensor_overhead() + ggml_graph_overhead(),
                                                  mem_buffer: nil, no_alloc: true)))
            defer { ggml_free(ctx) }
            let w = try #require(ggml_new_tensor_2d(ctx, GGML_TYPE_Q8_0, 8_192, 260))
            let x = try #require(ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 8_192, 1))
            let mm = try #require(ggml_mul_mat(ctx, w, x))
            if reference { ggml_set_output(mm) }
            let scaled = try #require(ggml_scale(ctx, mm, 0.25))
            let low = try #require(ggml_view_2d(ctx, scaled, 256, 1, 260 * 4, 0))
            let active = try #require(ggml_silu(ctx, low))
            let inject = try #require(ggml_view_2d(ctx, scaled, 4, 1, 260 * 4, 256 * 4))
            let scatter = try #require(ggml_sigmoid(ctx, inject))
            let graph = try #require(ggml_new_graph(ctx))
            for node in [active, scatter] {
                ggml_set_output(node)
                ggml_build_forward_expand(graph, node)
            }
            let buffer = try #require(ggml_backend_alloc_ctx_tensors(ctx, gpu))
            defer { ggml_backend_buffer_free(buffer) }
            weights.withUnsafeBytes { ggml_backend_tensor_set(w, $0.baseAddress, 0, $0.count) }
            input.withUnsafeBytes { ggml_backend_tensor_set(x, $0.baseAddress, 0, $0.count) }
            var probe = Float.nan
            ggml_backend_tensor_set(mm, &probe, 0, MemoryLayout<Float>.size)
            try #require(ggml_backend_graph_compute(gpu, graph) == GGML_STATUS_SUCCESS)
            // The three-output reference writes the raw matrix. The fusion
            // can elide it only if no other consumer needs it.
            probe = 0
            ggml_backend_tensor_get(mm, &probe, 0, MemoryLayout<Float>.size)
            #expect(probe.isNaN == (supported && !reference))
            return [scaled, active, scatter].map { node in
                var values = [Float](repeating: .nan, count: Int(ggml_nelements(node)))
                values.withUnsafeMutableBytes { ggml_backend_tensor_get(node, $0.baseAddress, 0, $0.count) }
                return values
            }
        }
        let expected = try run(true)
        let actual = try run(false)
        for (a, b) in zip(actual, expected) {
            let mismatch = a.indices.first { !a[$0].isFinite || a[$0].bitPattern != b[$0].bitPattern }
            #expect(mismatch == nil)
        }
        logMetalFixture("swift-hc-down", actual)
    }

    /// The one-token Swift graph reads and updates the same three-tap history.
    /// Observe the concatenation in the control to force the separate dispatches.
    @Test func recurrentConvolutionPreservesStateAndBothNorms() throws {
        let device = try #require(MTLCreateSystemDefaultDevice())
        guard device.supportsFamily(.apple7) else { return }
        llama_backend_init()
        let gpu = try #require(ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_GPU, nil))
        defer { ggml_backend_free(gpu) }
        let supported = (device.name == "Apple M1" || device.name.hasPrefix("Apple M1 ")) &&
            ProcessInfo.processInfo.environment["GGML_METAL_FUSION_DISABLE"] == nil

        enum Layout: CaseIterable {
            case decode, extraReader, shiftedCell, wrongWindow, otherHeads, prefill, crossChunk, longSpan
        }

        func run(_ layout: Layout, reference: Bool) throws -> [[Float]] {
            let ctx = try #require(ggml_init(.init(mem_size: 320 * ggml_tensor_overhead() + ggml_graph_overhead(),
                                                  mem_buffer: nil, no_alloc: true)))
            defer { ggml_free(ctx) }
            let tokens = layout == .prefill ? 2 : 1
            let n = Int64(tokens)
            let shift = layout == .shiftedCell ? 1 : 0
            let start = layout == .wrongWindow ? 0 : tokens
            let d = layout == .otherHeads ? 64 : 128
            let cache = try #require(ggml_new_tensor_1d(ctx, GGML_TYPE_F32, Int64(24_576 + shift)))
            let row = try #require(ggml_view_2d(ctx, cache, 24_576, 1, 98_304, 0))
            let previous = try #require(ggml_reshape_3d(ctx, row, 3, 8_192, 1))
            let qkvz = try #require(ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 12_288, n))
            let x = try #require(ggml_view_3d(ctx, qkvz, 8_192, n, 1, 49_152, 49_152 * tokens, 0))
            let column = try #require(ggml_transpose(ctx, x))
            let concat = try #require(ggml_concat(ctx, previous, column, 0))
            if reference { ggml_set_output(concat) }
            let last = try #require(ggml_view_3d(ctx, concat, 3, 8_192, 1,
                                               (3 + tokens) * 4, (3 + tokens) * 32_768, start * 4))
            let cell = try #require(ggml_view_2d(ctx, cache, 24_576, 1, 98_304, shift * 4))
            let update = try #require(ggml_cpy(ctx, last, cell))
            let graph = try #require(ggml_new_graph(ctx))
            if layout == .crossChunk {
                // The ordinary 256-node chunk ends just before the state copy.
                // A fused dispatch must fit entirely in the current encoder.
                for i in 0..<249 {
                    let padding = try #require(ggml_view_1d(ctx, qkvz, 1, i * 4))
                    ggml_build_forward_expand(graph, padding)
                }
            }
            ggml_build_forward_expand(graph, update)
            if layout == .crossChunk {
                #expect(ggml_graph_node(graph, 253) == concat)
                #expect(ggml_graph_node(graph, 256) == update)
            }
            if layout == .longSpan {
                // More intervening views than the raw fusion guard permits.
                for i in 0..<4 {
                    let padding = try #require(ggml_view_1d(ctx, qkvz, 1, i * 4))
                    ggml_build_forward_expand(graph, padding)
                }
            }
            let z = try #require(ggml_view_2d(ctx, qkvz, 4_096, n, 49_152, 32_768))
            ggml_build_forward_expand(graph, z)
            let kernel = try #require(ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 4, 8_192))
            let conv = try #require(ggml_ssm_conv(ctx, concat, kernel))
            let raw = try #require(ggml_silu(ctx, conv))
            var outputs = [raw]
            for offset in [0, 8_192] {
                let head = try #require(ggml_view_4d(ctx, raw, Int64(d), Int64(2_048 / d), n, 1,
                                                   d * 4, 32_768, 32_768 * tokens, offset))
                let norm = try #require(ggml_rms_norm(ctx, head, 1e-6 / Float(d)))
                let scaled = try #require(ggml_scale(ctx, norm, 1 / Float(d).squareRoot()))
                ggml_build_forward_expand(graph, scaled)
                outputs.append(scaled)
            }
            if layout == .extraReader {
                let late = try #require(ggml_scale(ctx, concat, 0.5))
                ggml_build_forward_expand(graph, late)
                outputs.append(late)
            }
            let buffer = try #require(ggml_backend_alloc_ctx_tensors(ctx, gpu))
            defer { ggml_backend_buffer_free(buffer) }
            var seed: UInt32 = 971
            func values(_ count: Int) -> [Float] {
                (0..<count).map { _ in
                    seed = seed &* 1_664_525 &+ 1_013_904_223
                    return Float(Int(seed >> 20) - 2_048) / 2_048
                }
            }
            let weights = values(32_768)
            weights.withUnsafeBytes { ggml_backend_tensor_set(kernel, $0.baseAddress, 0, $0.count) }
            var history = values(24_576 + shift)
            history.withUnsafeBytes { ggml_backend_tensor_set(cache, $0.baseAddress, 0, $0.count) }
            var result: [[Float]] = []
            for step in 0..<5 {
                let input = values(12_288 * tokens)
                input.withUnsafeBytes { ggml_backend_tensor_set(qkvz, $0.baseAddress, 0, $0.count) }
                // alloc_ctx_tensors retains a distinct backing allocation for
                // concat. Only the full fusion leaves this dead output untouched.
                var probe = Float.nan
                ggml_backend_tensor_set(concat, &probe, 0, MemoryLayout<Float>.size)
                try #require(ggml_backend_graph_compute(gpu, graph) == GGML_STATUS_SUCCESS)
                probe = 0
                ggml_backend_tensor_get(concat, &probe, 0, MemoryLayout<Float>.size)
                let env = ProcessInfo.processInfo.environment
                if layout != .crossChunk ||
                    (env["GGML_METAL_FUSION_DEBUG"] == nil && env["GGML_METAL_CAPTURE_COMPUTE"] == nil) {
                    #expect(probe.isNaN == (supported && !reference && layout == .decode))
                }
                let old = history
                for channel in 0..<8_192 {
                    for tap in 0..<3 {
                        let index = start + tap
                        history[shift + 3 * channel + tap] = index < 3 ?
                            old[3 * channel + index] : input[(index - 3) * 12_288 + channel]
                    }
                }
                var observed = [Float](repeating: .nan, count: history.count)
                observed.withUnsafeMutableBytes { ggml_backend_tensor_get(cache, $0.baseAddress, 0, $0.count) }
                let bad = history.indices.first { history[$0].bitPattern != observed[$0].bitPattern }
                #expect(bad == nil, "History mismatch for \(layout) at step \(step)")
                result.append(observed)
                for node in outputs + [qkvz] {
                    var data = [Float](repeating: .nan, count: Int(ggml_nelements(node)))
                    data.withUnsafeMutableBytes { ggml_backend_tensor_get(node, $0.baseAddress, 0, $0.count) }
                    result.append(data)
                }
            }
            return result
        }

        for layout in Layout.allCases {
            let expected = try run(layout, reference: true)
            let actual = try run(layout, reference: false)
            for (a, b) in zip(actual, expected) {
                let mismatch = a.indices.first { !a[$0].isFinite || a[$0].bitPattern != b[$0].bitPattern }
                #expect(mismatch == nil, "Changed recurrent result for \(layout)")
            }
            if layout == .decode { logMetalFixture("swift-gdn-prepare", actual) }
        }
    }

    /// The full Swift-Qwen4 head uses eight rows per SIMD group. Its two
    /// halves force generic decode over exactly the same quantized bytes.
    @Test func outputHeadMatchesGenericBitForBit() throws {
        let device = try #require(MTLCreateSystemDefaultDevice())
        guard device.supportsFamily(.apple7) else { return }
        llama_backend_init()
        let gpu = try #require(ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_GPU, nil))
        defer { ggml_backend_free(gpu) }
        let ctx = try #require(ggml_init(.init(mem_size: 12 * ggml_tensor_overhead() + ggml_graph_overhead(),
                                              mem_buffer: nil, no_alloc: true)))
        defer { ggml_free(ctx) }
        let width = 2_048, rows = 248_320, tile = 256
        let bytesPerRow = ggml_row_size(GGML_TYPE_Q5_K, Int64(width))
        let weights = try #require(ggml_new_tensor_2d(ctx, GGML_TYPE_Q5_K, Int64(width), Int64(rows)))
        let input = try #require(ggml_new_tensor_2d(ctx, GGML_TYPE_F32, Int64(width), 1))
        let graph = try #require(ggml_new_graph(ctx))
        let full = try #require(ggml_mul_mat(ctx, weights, input))
        try #require(ggml_backend_supports_op(gpu, full))
        ggml_build_forward_expand(graph, full)
        let slices = try [0, rows / 2].map { start in
            let view = try #require(ggml_view_2d(ctx, weights, Int64(width), Int64(rows / 2),
                                                bytesPerRow, start * bytesPerRow))
            let half = try #require(ggml_mul_mat(ctx, view, input))
            ggml_build_forward_expand(graph, half)
            return half
        }
        let buffer = try #require(ggml_backend_alloc_ctx_tensors(ctx, gpu))
        defer { ggml_backend_buffer_free(buffer) }

        // Generate one small tile, then vary the first block scale in every
        // row across tiles. Only the backend holds a full 333 MiB allocation.
        var seed: UInt32 = 709
        func sample() -> Float {
            seed = seed &* 1_664_525 &+ 1_013_904_223
            return Float(seed >> 8) / 8_388_608 - 1
        }
        let values = (0..<(width * tile)).map { _ in sample() }
        var bytes = [UInt8](repeating: 0, count: bytesPerRow * tile)
        let written = bytes.withUnsafeMutableBytes {
            ggml_quantize_chunk(GGML_TYPE_Q5_K, values, $0.baseAddress, 0, Int64(tile), Int64(width), nil)
        }
        try #require(written == bytes.count && rows.isMultiple(of: tile))
        for start in stride(from: 0, to: rows, by: tile) {
            let scale = Float16(0.0004 + Float(start / tile) * 0.0000004).bitPattern
            for offset in stride(from: 0, to: bytes.count, by: bytesPerRow) {
                bytes[offset] = UInt8(truncatingIfNeeded: scale)
                bytes[offset + 1] = UInt8(scale >> 8)
            }
            bytes.withUnsafeBytes {
                ggml_backend_tensor_set(weights, $0.baseAddress, start * bytesPerRow, $0.count)
            }
        }
        let x = (0..<width).map { _ in sample() }
        x.withUnsafeBytes { ggml_backend_tensor_set(input, $0.baseAddress, 0, $0.count) }
        try #require(ggml_backend_graph_compute(gpu, graph) == GGML_STATUS_SUCCESS)
        var y = [Float](repeating: .nan, count: rows)
        y.withUnsafeMutableBytes { ggml_backend_tensor_get(full, $0.baseAddress, 0, $0.count) }
        #expect(y[0] != y[rows / 2])
        for (index, slice) in slices.enumerated() {
            var ref = [Float](repeating: .nan, count: rows / 2)
            ref.withUnsafeMutableBytes { ggml_backend_tensor_get(slice, $0.baseAddress, 0, $0.count) }
            let mismatch = ref.indices.first {
                !ref[$0].isFinite || y[index * (rows / 2) + $0].bitPattern != ref[$0].bitPattern
            }
            #expect(mismatch == nil)
        }
        logMetalFixture("decode-q5_k-248320-1", [y])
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
