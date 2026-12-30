import Accelerate
import Foundation
import LlamaCpp
import Metal
import Testing

/// Dense projections in the low-bit codebook formats, on synthetic blocks.
/// The control reads the same activations through a view with padded rows.
/// No staged path accepts that, so it runs the original kernel.
@Suite("Metal dense IQ projections", .serialized)
struct IQPrefillTests {
    static let formats = [
        GGML_TYPE_IQ1_S, GGML_TYPE_IQ2_XXS, GGML_TYPE_IQ2_XS, GGML_TYPE_IQ2_S, GGML_TYPE_IQ3_XXS, GGML_TYPE_IQ3_S,
    ]

    /// These paths are limited to the GPU they were written for.
    static let supported: Bool = {
        guard let device = MTLCreateSystemDefaultDevice() else { return false }
        return device.supportsFamily(.apple7) && device.name == "Apple M1 Max"
    }()

    // Bit patterns of the FP16 block scale: 1/32 up to 1/16, exactly 1/32
    // (every weight then fits a half), and subnormal scales.
    private static let ordinary: ClosedRange<UInt16> = 0x2800...0x2BFF
    private static let exact: ClosedRange<UInt16> = 0x2800...0x2800
    private static let subnormal: ClosedRange<UInt16> = 0x0100...0x03FF

    @Test func onlyEligibleProjectionsReservePackedActivations() throws {
        llama_backend_init()
        let gpu = try #require(ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_GPU, nil))
        defer { ggml_backend_free(gpu) }
        let ctx = try #require(ggml_init(.init(mem_size: 160 * ggml_tensor_overhead(),
                                              mem_buffer: nil, no_alloc: true)))
        defer { ggml_free(ctx) }
        func check(_ type: ggml_type, _ k: Int, _ rows: Int, _ tokens: Int, batches: Int = 1,
                   precision: ggml_prec? = nil, staged: Bool) throws {
            let w = try #require(ggml_new_tensor_3d(ctx, type, Int64(k), Int64(rows), Int64(batches)))
            let x = try #require(ggml_new_tensor_3d(ctx, GGML_TYPE_F32, Int64(k), Int64(tokens), Int64(batches)))
            let op = try #require(ggml_mul_mat(ctx, w, x))
            if let precision { try #require(ggml_prec_set_src(op, precision, 1)) }
            let scratch = reserved(gpu, op)
            #expect(scratch == (staged && Self.supported ? packed(k, tokens, after: op) : 0),
                    "\(name(type)) \(k)x\(rows), \(tokens) tokens")
            // At most 32 MiB of activations behind the 32-byte output padding.
            #expect(scratch < 33_554_432 + 32)
        }
        // The dense shapes of a model with 6,656 channels.
        try check(GGML_TYPE_IQ3_S, 6_656, 19_968, 512, staged: true)
        try check(GGML_TYPE_IQ1_S, 6_656, 19_968, 65, staged: true)
        try check(GGML_TYPE_IQ2_XXS, 19_968, 6_656, 512, staged: true)
        try check(GGML_TYPE_IQ2_S, 6_656, 4_096, 198, staged: true)
        try check(GGML_TYPE_IQ2_XS, 4_096, 6_656, 512, staged: true)
        try check(GGML_TYPE_IQ3_XXS, 6_656, 202_048, 80, staged: true)
        // Another family's shapes and the smallest eligible projection.
        try check(GGML_TYPE_IQ3_S, 5_120, 17_408, 300, staged: true)
        try check(GGML_TYPE_IQ3_XXS, 17_408, 5_120, 512, staged: true)
        try check(GGML_TYPE_IQ2_S, 2_048, 2_048, 65, staged: true)
        try check(GGML_TYPE_IQ3_S, 6_656, 19_968, 512, precision: GGML_PREC_F16, staged: true)

        // 832 tokens are 13 strips of 64, the last that fit the bound.
        try check(GGML_TYPE_IQ2_XXS, 19_968, 6_656, 832, staged: true)
        try check(GGML_TYPE_IQ2_XXS, 19_968, 6_656, 833, staged: false)
        try check(GGML_TYPE_IQ2_XXS, 19_968, 6_656, 2_048, staged: false)
        try check(GGML_TYPE_IQ3_S, 6_656, 19_968, 2_048, staged: true)
        // Up to 16 tokens keep the vector and few-row kernels.
        for tokens in [1, 2, 16] { try check(GGML_TYPE_IQ3_S, 6_656, 19_968, tokens, staged: false) }
        for tokens in [17, 64] { try check(GGML_TYPE_IQ3_S, 6_656, 19_968, tokens, staged: true) }
        try check(GGML_TYPE_IQ3_S, 1_792, 4_096, 512, staged: false)
        try check(GGML_TYPE_IQ3_S, 4_096, 1_984, 512, staged: false)
        try check(GGML_TYPE_IQ3_S, 4_096, 2_080, 512, staged: false)
        try check(GGML_TYPE_IQ3_S, 6_656, 256, 512, staged: false)
        try check(GGML_TYPE_IQ3_S, 6_656, 4_096, 512, batches: 2, staged: false)
        try check(GGML_TYPE_IQ3_S, 6_656, 4_096, 512, precision: GGML_PREC_F32, staged: false)
        try check(GGML_TYPE_IQ3_S, 6_656, 4_096, 512, precision: GGML_PREC_BF16, staged: false)
        for type in [GGML_TYPE_IQ1_M, GGML_TYPE_IQ4_XS, GGML_TYPE_IQ4_NL, GGML_TYPE_Q2_K, GGML_TYPE_Q3_K] {
            try check(type, 6_656, 4_096, 512, staged: false)
        }

        // Aligned nonzero views stay eligible; a misaligned input view keeps
        // the original kernel.
        let wParent = try #require(ggml_new_tensor_2d(ctx, GGML_TYPE_IQ3_S, 2_048, 2_049))
        let wRow = ggml_row_size(GGML_TYPE_IQ3_S, 2_048)
        let wAligned = try #require(ggml_view_2d(ctx, wParent, 2_048, 2_048, wRow, wRow))
        let xParent = try #require(ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 2_048 * 65))
        let xAligned = try #require(ggml_view_2d(ctx, xParent, 2_048, 64, 2_048 * 4, 2_048 * 4))
        let xMisaligned = try #require(ggml_view_2d(ctx, xParent, 2_048, 64, 2_048 * 4, 4))
        let alignedOp = try #require(ggml_mul_mat(ctx, wAligned, xAligned))
        let misalignedOp = try #require(ggml_mul_mat(ctx, wAligned, xMisaligned))
        #expect(reserved(gpu, alignedOp) == (Self.supported ? packed(2_048, 64, after: alignedOp) : 0))
        #expect(reserved(gpu, misalignedOp) == 0)
    }

    /// Ends in every kind of partial fragment, strip and 128-token tile.
    @Test(arguments: IQPrefillTests.formats)
    func sharedTilesMatchTheOriginalKernelBitForBit(_ type: ggml_type) throws {
        for tokens in [65, 72, 73, 96, 97, 127, 128, 129, 161, 198, 255, 256, 257, 449, 512, 513] {
            try compare(type, 2_048, 2_048, tokens, log: tokens == 198 || tokens == 512)
        }
        // An odd number of blocks per row and of 64-row groups.
        try compare(type, 2_304, 2_112, 131)
        try compare(type, 2_048, 2_048, 130, scales: Self.subnormal)
    }

    /// Three to eight populated fragments, complete and partial, on strips
    /// of 8 rows and, from 8,192 outputs, of 16.
    @Test(arguments: IQPrefillTests.formats)
    func shortStripsMatchTheOriginalKernelBitForBit(_ type: ggml_type) throws {
        for tokens in [17, 24, 25, 32, 33, 40, 41, 48, 49, 56, 57, 64] {
            try compare(type, 2_048, 2_048, tokens, log: tokens == 41)
        }
        for tokens in [17, 31, 40, 47, 49, 64] {
            try compare(type, 2_048, 8_192, tokens, log: tokens == 64)
        }
        try compare(type, 2_304, 2_112, 43, scales: Self.subnormal)
    }

    @Test(.enabled(if: IQPrefillTests.supported, "Needs an Apple M1 Max"), arguments: [
        (GGML_TYPE_IQ1_S, 6_656, 19_968), (GGML_TYPE_IQ2_S, 6_656, 19_968), (GGML_TYPE_IQ3_S, 6_656, 19_968),
        (GGML_TYPE_IQ2_XXS, 19_968, 6_656), (GGML_TYPE_IQ3_XXS, 19_968, 6_656), (GGML_TYPE_IQ2_XS, 4_096, 6_656),
    ])
    func fullSizeProjectionsMatchTheOriginalKernel(_ type: ggml_type, _ k: Int, _ rows: Int) throws {
        for tokens in [40, 198, 512] { try compare(type, k, rows, tokens) }
    }

    @Test func ineligibleShapesKeepTheOriginalKernel() throws {
        try compare(GGML_TYPE_IQ2_XXS, 2_048, 2_080, 130, staged: false)
        try compare(GGML_TYPE_IQ2_S, 1_792, 2_048, 130, staged: false)
        // One token more than the activation scratch may hold.
        try compare(GGML_TYPE_IQ3_XXS, 19_968, 2_048, 833, staged: false)
    }

    /// One row into its parent, a view with 2,304 columns loses the 16-byte
    /// weight alignment. It keeps the original kernel and the same answer.
    @Test func misalignedWeightsKeepTheOriginalKernel() throws {
        let type = GGML_TYPE_IQ3_S, k = 2_304, rows = 2_048, tokens = 130
        let rowBytes = ggml_row_size(type, Int64(k))
        try #require(rowBytes % 16 != 0)
        try withMetal { gpu, ctx in
            let parent = try #require(ggml_new_tensor_2d(ctx, type, Int64(k), Int64(rows + 1)))
            let shifted = try #require(ggml_view_2d(ctx, parent, Int64(k), Int64(rows), rowBytes, rowBytes))
            let aligned = try #require(ggml_new_tensor_2d(ctx, type, Int64(k), Int64(rows)))
            let x = try #require(ggml_new_tensor_2d(ctx, GGML_TYPE_F32, Int64(k), Int64(tokens)))
            let control = try #require(ggml_mul_mat(ctx, shifted, x))
            let result = try #require(ggml_mul_mat(ctx, aligned, x))
            #expect(reserved(gpu, control) == 0)
            #expect((reserved(gpu, result) > 0) == Self.supported)
            let graph = try #require(ggml_new_graph(ctx))
            ggml_build_forward_expand(graph, control)
            ggml_build_forward_expand(graph, result)
            let buffer = try #require(ggml_backend_alloc_ctx_tensors(ctx, gpu))
            defer { ggml_backend_buffer_free(buffer) }

            fill(parent, try blocks(type, Self.ordinary, seed: 31))
            var bytes = [UInt8](repeating: 0, count: rowBytes * rows)
            bytes.withUnsafeMutableBytes { ggml_backend_tensor_get(parent, $0.baseAddress, rowBytes, $0.count) }
            bytes.withUnsafeBytes { ggml_backend_tensor_set(aligned, $0.baseAddress, 0, $0.count) }
            let input = noise(k * tokens, seed: 33)
            input.withUnsafeBytes { ggml_backend_tensor_set(x, $0.baseAddress, 0, $0.count) }
            try #require(ggml_backend_graph_compute(gpu, graph) == GGML_STATUS_SUCCESS)
            expectSameBits(values(result), values(control), "one-row offset")
        }
    }

    /// Contiguous weight and activation views with 16-byte-aligned nonzero
    /// offsets still run the packed path across R=1 short, R=2 short and wide
    /// tiles, and never read the guard rows bordering either view.
    @Test(arguments: IQPrefillTests.formats)
    func alignedNonzeroViewsUseThePackedPath(_ type: ggml_type) throws {
        let k = 2_048
        let wRowBytes = ggml_row_size(type, Int64(k))
        let xRowBytes = k * 4, pitch = xRowBytes + 16
        try #require(wRowBytes > 0 && wRowBytes % 16 == 0)
        try #require(xRowBytes > 0 && xRowBytes % 16 == 0)
        for (rows, tokens) in [(2_048, 41), (8_192, 64), (2_048, 130)] {
            try withMetal { gpu, ctx in
                let wParent = try #require(ggml_new_tensor_2d(ctx, type, Int64(k), Int64(rows + 2)))
                let wView = try #require(ggml_view_2d(ctx, wParent, Int64(k), Int64(rows), wRowBytes, wRowBytes))
                let ctrlW = try #require(ggml_new_tensor_2d(ctx, type, Int64(k), Int64(rows)))
                let xParent = try #require(ggml_new_tensor_2d(ctx, GGML_TYPE_F32, Int64(k), Int64(tokens + 2)))
                let xView = try #require(ggml_view_2d(ctx, xParent, Int64(k), Int64(tokens), xRowBytes, xRowBytes))
                let ctrlParent = try #require(ggml_new_tensor_2d(ctx, GGML_TYPE_F32, Int64(k + 4), Int64(tokens)))
                let ctrlPadded = try #require(ggml_view_2d(ctx, ctrlParent, Int64(k), Int64(tokens), pitch, 0))
                let result = try #require(ggml_mul_mat(ctx, wView, xView))
                let control = try #require(ggml_mul_mat(ctx, ctrlW, ctrlPadded))
                let label = "\(name(type)) aligned views \(k)x\(rows), \(tokens) tokens"
                #expect(reserved(gpu, result) == (Self.supported ? packed(k, tokens, after: result) : 0), "\(label)")
                #expect(reserved(gpu, control) == 0, "\(label)")
                let graph = try #require(ggml_new_graph(ctx))
                for node in [result, control] {
                    try #require(ggml_backend_supports_op(gpu, node))
                    ggml_build_forward_expand(graph, node)
                }
                let buffer = try #require(ggml_backend_alloc_ctx_tensors(ctx, gpu))
                defer { ggml_backend_buffer_free(buffer) }
                let probe = Self.supported ? try overlay(ctx, result, count: 8) : nil

                fill(wParent, try blocks(type, Self.ordinary, seed: 53))
                var wBytes = [UInt8](repeating: 0, count: wRowBytes * rows)
                wBytes.withUnsafeMutableBytes { ggml_backend_tensor_get(wParent, $0.baseAddress, wRowBytes, $0.count) }
                wBytes.withUnsafeBytes { ggml_backend_tensor_set(ctrlW, $0.baseAddress, 0, $0.count) }
                // Surrounding rows in xParent and padded columns in ctrlParent stay NaN.
                ggml_backend_tensor_memset(xParent, 0xFF, 0, ggml_nbytes(xParent))
                ggml_backend_tensor_memset(ctrlParent, 0xFF, 0, ggml_nbytes(ctrlParent))
                let input = noise(k * tokens, seed: 59)
                input.withUnsafeBytes { raw in
                    ggml_backend_tensor_set(xParent, raw.baseAddress, xRowBytes, raw.count)
                    for token in 0..<tokens {
                        ggml_backend_tensor_set(ctrlParent, raw.baseAddress! + token * xRowBytes, token * pitch, xRowBytes)
                    }
                }
                if let probe { ggml_backend_tensor_memset(probe, 0xFF, 0, ggml_nbytes(probe)) }
                try #require(ggml_backend_graph_compute(gpu, graph) == GGML_STATUS_SUCCESS)
                if let probe {
                    var halves = [UInt16](repeating: 0xFFFF, count: 8)
                    halves.withUnsafeMutableBytes { ggml_backend_tensor_get(probe, $0.baseAddress, 0, $0.count) }
                    #expect(!halves.contains(0xFFFF), "\(label): the packed path did not run")
                }
                expectSameBits(values(result), values(control), label)
            }
        }
    }

    /// One-hot activations read single columns, so each output is a weight.
    /// The CPU decoder is an independent reference for every format across
    /// the R=1 short (2,048 rows), R=2 short (8,192 rows) and wide paths.
    @Test(arguments: IQPrefillTests.formats)
    func oneHotTokensReadTheDecodedWeights(_ type: ggml_type) throws {
        let k = 2_048
        for (rows, tokens) in [(2_048, 64), (8_192, 64), (2_048, 256)] {
            try withMetal { gpu, ctx in
                let w = try #require(ggml_new_tensor_2d(ctx, type, Int64(k), Int64(rows)))
                let x = try #require(ggml_new_tensor_2d(ctx, GGML_TYPE_F32, Int64(k), Int64(tokens)))
                let y = try #require(ggml_mul_mat(ctx, w, x))
                let label = "\(name(type)) \(k)x\(rows), \(tokens) tokens"
                #expect(reserved(gpu, y) == (Self.supported ? packed(k, tokens, after: y) : 0), "\(label)")
                let graph = try #require(ggml_new_graph(ctx))
                ggml_build_forward_expand(graph, y)
                let buffer = try #require(ggml_backend_alloc_ctx_tensors(ctx, gpu))
                defer { ggml_backend_buffer_free(buffer) }
                let probe = Self.supported ? try overlay(ctx, y, count: 8) : nil

                fill(w, try blocks(type, Self.exact, seed: 5))
                var bytes = [UInt8](repeating: 0, count: ggml_nbytes(w))
                bytes.withUnsafeMutableBytes { ggml_backend_tensor_get(w, $0.baseAddress, 0, $0.count) }
                var weights = [Float](repeating: .nan, count: k * rows)
                let traits = try #require(ggml_get_type_traits(type))
                let decode = try #require(traits.pointee.to_float)
                bytes.withUnsafeBytes { raw in
                    weights.withUnsafeMutableBufferPointer { decode(raw.baseAddress, $0.baseAddress, Int64(k * rows)) }
                }

                // Spread over the row and all eight positions within a fragment.
                func column(_ token: Int) -> Int { token * (k / tokens) + token % 8 }
                var input = [Float](repeating: 0, count: k * tokens)
                for token in 0..<tokens { input[token * k + column(token)] = 1 }
                input.withUnsafeBytes { ggml_backend_tensor_set(x, $0.baseAddress, 0, $0.count) }
                if let probe { ggml_backend_tensor_memset(probe, 0xFF, 0, ggml_nbytes(probe)) }
                try #require(ggml_backend_graph_compute(gpu, graph) == GGML_STATUS_SUCCESS)
                if let probe {
                    var halves = [UInt16](repeating: 0xFFFF, count: 8)
                    halves.withUnsafeMutableBytes { ggml_backend_tensor_get(probe, $0.baseAddress, 0, $0.count) }
                    #expect(!halves.contains(0xFFFF), "\(label): the packed path did not run")
                }
                let output = values(y)
                let wrong = output.indices.first { output[$0] != weights[($0 % rows) * k + column($0 / rows)] }
                #expect(wrong == nil, "\(label) differs from the decoded weights")
            }
        }
    }

    /// The scratch still holds the packed activations after a run. Rows past
    /// the last token repeat it, and nothing reaches the next allocation.
    @Test(.enabled(if: IQPrefillTests.supported, "Needs an Apple M1 Max"), arguments: [17, 65, 130, 512])
    func packedActivationsFillOnlyTheirScratch(_ tokens: Int) throws {
        let k = 2_048, rows = 2_048, strips = (tokens + 63) / 64 * 2
        try withMetal { gpu, ctx in
            let w = try #require(ggml_new_tensor_2d(ctx, GGML_TYPE_IQ2_XXS, Int64(k), Int64(rows)))
            let x = try #require(ggml_new_tensor_2d(ctx, GGML_TYPE_F32, Int64(k), Int64(tokens)))
            let y = try #require(ggml_mul_mat(ctx, w, x))
            // Allocation follows creation order, so this one sits behind y.
            let next = try #require(ggml_new_tensor_1d(ctx, GGML_TYPE_I32, 4_096))
            let graph = try #require(ggml_new_graph(ctx))
            ggml_build_forward_expand(graph, y)
            let buffer = try #require(ggml_backend_alloc_ctx_tensors(ctx, gpu))
            defer { ggml_backend_buffer_free(buffer) }
            let scratch = try overlay(ctx, y, count: strips * 32 * k)

            fill(w, try blocks(GGML_TYPE_IQ2_XXS, Self.ordinary, seed: 9))
            let input = noise(k * tokens, seed: 21)
            input.withUnsafeBytes { ggml_backend_tensor_set(x, $0.baseAddress, 0, $0.count) }
            ggml_backend_tensor_memset(scratch, 0xFF, 0, ggml_nbytes(scratch))
            ggml_backend_tensor_memset(next, 0xA5, 0, ggml_nbytes(next))
            try #require(ggml_backend_graph_compute(gpu, graph) == GGML_STATUS_SUCCESS)

            var halves = [Float16](repeating: 0, count: strips * 32 * k)
            halves.withUnsafeMutableBytes { ggml_backend_tensor_get(scratch, $0.baseAddress, 0, $0.count) }
            // Each lane l of an 8x8 fragment holds a pair of columns on row
            // 4*(l/16) + (l/2)%4. An unwritten half is NaN and fails too.
            let fragments = k / 8
            let wrong = halves.indices.first { i in
                let half = i % 8, lane = i / 8 % 32, block = i / 256
                let laneRow: Int = lane / 16 * 4 + lane / 2 % 4
                let laneColumn: Int = lane / 8 % 2 * 4 + lane % 2 * 2
                let row: Int = block / fragments * 32 + half / 2 * 8 + laneRow
                let column: Int = block % fragments * 8 + laneColumn + half % 2
                let expected = input[min(row, tokens - 1) * k + column]
                return !(abs(Float(halves[i]) - expected) < 0.001)
            }
            #expect(wrong == nil, "Unexpected packed activation")
            var guardWords = [UInt32](repeating: 0, count: 4_096)
            guardWords.withUnsafeMutableBytes { ggml_backend_tensor_get(next, $0.baseAddress, 0, $0.count) }
            #expect(guardWords.allSatisfy { $0 == 0xA5A5_A5A5 })
        }
    }

    // MARK: - Comparison

    /// Projects through two weights that share an input, as a gated FFN does,
    /// and repeats the graph with new activations to expose stale scratch.
    private func compare(_ type: ggml_type, _ k: Int, _ rows: Int, _ tokens: Int, staged: Bool = true,
                         scales: ClosedRange<UInt16> = IQPrefillTests.ordinary, log: Bool = false) throws {
        let rowBytes = k * 4, pitch = rowBytes + 16
        try withMetal { gpu, ctx in
            let x = try #require(ggml_new_tensor_2d(ctx, GGML_TYPE_F32, Int64(k), Int64(tokens)))
            let parent = try #require(ggml_new_tensor_2d(ctx, GGML_TYPE_F32, Int64(k + 4), Int64(tokens)))
            let padded = try #require(ggml_view_2d(ctx, parent, Int64(k), Int64(tokens), pitch, 0))
            let graph = try #require(ggml_new_graph(ctx))
            let label = "\(name(type)) \(k)x\(rows), \(tokens) tokens"
            let packs = staged && Self.supported
            let pairs = try (0..<2).map { _ in
                let w = try #require(ggml_new_tensor_2d(ctx, type, Int64(k), Int64(rows)))
                let result = try #require(ggml_mul_mat(ctx, w, x))
                let control = try #require(ggml_mul_mat(ctx, w, padded))
                #expect(reserved(gpu, result) == (packs ? packed(k, tokens, after: result) : 0), "\(label)")
                #expect(reserved(gpu, control) == 0, "\(label)")
                for node in [result, control] {
                    try #require(ggml_backend_supports_op(gpu, node))
                    ggml_build_forward_expand(graph, node)
                }
                return (w: w, result: result, control: control)
            }
            let buffer = try #require(ggml_backend_alloc_ctx_tensors(ctx, gpu))
            defer { ggml_backend_buffer_free(buffer) }
            let probes = try (packs ? pairs : []).map { pair in try overlay(ctx, pair.result, count: 8) }
            for (i, pair) in pairs.enumerated() { fill(pair.w, try blocks(type, scales, seed: UInt32(41 + i))) }
            // No kernel may read the padding, which stays NaN.
            ggml_backend_tensor_memset(parent, 0xFF, 0, ggml_nbytes(parent))

            var outputs: [[Float]] = []
            for pass in 0..<2 {
                let input = noise(k * tokens, seed: UInt32(71 + pass))
                input.withUnsafeBytes { raw in
                    ggml_backend_tensor_set(x, raw.baseAddress, 0, raw.count)
                    for token in 0..<tokens {
                        ggml_backend_tensor_set(parent, raw.baseAddress! + token * rowBytes, token * pitch, rowBytes)
                    }
                }
                for probe in probes { ggml_backend_tensor_memset(probe, 0xFF, 0, ggml_nbytes(probe)) }
                try #require(ggml_backend_graph_compute(gpu, graph) == GGML_STATUS_SUCCESS)
                for probe in probes {
                    // The original kernel never writes the scratch.
                    var halves = [UInt16](repeating: 0xFFFF, count: 8)
                    halves.withUnsafeMutableBytes { ggml_backend_tensor_get(probe, $0.baseAddress, 0, $0.count) }
                    #expect(!halves.contains(0xFFFF), "\(label): the packed path did not run")
                }
                for pair in pairs {
                    let output = values(pair.result)
                    expectSameBits(output, values(pair.control), label)
                    outputs.append(output)
                }
            }
            #expect(outputs[0] != outputs[1] && outputs[0] != outputs[2], "\(label)")
            if log { logMetalFixture("iq-prefill-\(name(type))-\(rows)-\(tokens)", outputs) }
        }
    }

    private func expectSameBits(_ actual: [Float], _ expected: [Float], _ label: String) {
        // An infinite, NaN or all-zero control would prove nothing.
        let energy = vDSP.sumOfSquares(expected)
        #expect(energy.isFinite && energy > 0, "\(label)")
        let same = actual.withUnsafeBytes { a in
            expected.withUnsafeBytes { b in a.count == b.count && memcmp(a.baseAddress!, b.baseAddress!, a.count) == 0 }
        }
        #expect(same, "\(label): output bits differ from the original kernel")
    }

    // MARK: - Fixtures

    private func withMetal(_ body: (ggml_backend_t, OpaquePointer) throws -> Void) throws {
        let device = try #require(MTLCreateSystemDefaultDevice())
        guard device.supportsFamily(.apple7) else { return }
        llama_backend_init()
        let gpu = try #require(ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_GPU, nil))
        defer { ggml_backend_free(gpu) }
        let ctx = try #require(ggml_init(.init(mem_size: 16 * ggml_tensor_overhead() + ggml_graph_overhead(),
                                              mem_buffer: nil, no_alloc: true)))
        defer { ggml_free(ctx) }
        try body(gpu, ctx)
    }

    /// Bytes that Metal allocates behind the logical output.
    private func reserved(_ gpu: ggml_backend_t, _ op: UnsafeMutablePointer<ggml_tensor>) -> Int {
        ggml_backend_buft_get_alloc_size(ggml_backend_get_default_buffer_type(gpu), op) - ggml_nbytes(op)
    }

    /// Half activations padded to 64 tokens, from the next multiple of 32.
    private func packed(_ k: Int, _ tokens: Int, after op: UnsafeMutablePointer<ggml_tensor>) -> Int {
        let bytes = ggml_nbytes(op)
        let padding = (bytes + 31) / 32 * 32 - bytes
        let columns = (tokens + 63) / 64 * 64
        return padding + columns * k * 2
    }

    /// Binds a test-only tensor to the start of an output's scratch.
    private func overlay(_ ctx: OpaquePointer, _ op: UnsafeMutablePointer<ggml_tensor>,
                         count: Int) throws -> UnsafeMutablePointer<ggml_tensor> {
        let backing = try #require(op.pointee.buffer)
        let data = try #require(op.pointee.data)
        let start = (ggml_nbytes(op) + 31) / 32 * 32
        try #require(start + count * 2 <= ggml_backend_buffer_get_alloc_size(backing, op))
        let probe = try #require(ggml_new_tensor_1d(ctx, GGML_TYPE_F16, Int64(count)))
        try #require(ggml_backend_tensor_alloc(backing, probe, data.advanced(by: start)) == GGML_STATUS_SUCCESS)
        return probe
    }

    /// A prime number of blocks. After the FP16 scale, every bit pattern is a
    /// legal codebook index, sign or sub-block scale.
    private func blocks(_ type: ggml_type, _ scales: ClosedRange<UInt16>, seed: UInt32) throws -> [UInt8] {
        let size = try #require(ggml_get_type_traits(type)).pointee.type_size
        var state = seed
        func next() -> UInt32 {
            state = state &* 1_664_525 &+ 1_013_904_223
            return state >> 8
        }
        var bytes = (0..<(size * 1_021)).map { _ in UInt8(truncatingIfNeeded: next() >> 8) }
        for start in stride(from: 0, to: bytes.count, by: size) {
            let scale = scales.lowerBound + UInt16(next() % UInt32(scales.count))
            bytes[start] = UInt8(truncatingIfNeeded: scale)
            bytes[start + 1] = UInt8(scale >> 8)
        }
        return bytes
    }

    /// Repeats the blocks through a contiguous tensor.
    private func fill(_ tensor: UnsafeMutablePointer<ggml_tensor>, _ blocks: [UInt8]) {
        let size = ggml_nbytes(tensor)
        blocks.withUnsafeBytes { raw in
            for offset in stride(from: 0, to: size, by: raw.count) {
                ggml_backend_tensor_set(tensor, raw.baseAddress, offset, min(raw.count, size - offset))
            }
        }
    }

    /// Values in [-1, 1) with a prime period, so token rows differ.
    private func noise(_ count: Int, seed: UInt32) -> [Float] {
        var state = seed
        let period = (0..<4_099).map { _ -> Float in
            state = state &* 1_664_525 &+ 1_013_904_223
            return Float(state >> 8) / 8_388_608 - 1
        }
        return [Float](unsafeUninitializedCapacity: count) { buffer, initialized in
            for start in stride(from: 0, to: count, by: period.count) {
                (buffer.baseAddress! + start).initialize(from: period, count: min(period.count, count - start))
            }
            initialized = count
        }
    }

    private func values(_ tensor: UnsafeMutablePointer<ggml_tensor>) -> [Float] {
        var result = [Float](repeating: .nan, count: Int(ggml_nelements(tensor)))
        result.withUnsafeMutableBytes { ggml_backend_tensor_get(tensor, $0.baseAddress, 0, $0.count) }
        return result
    }

    private func name(_ type: ggml_type) -> String {
        String(cString: ggml_type_name(type))
    }
}
