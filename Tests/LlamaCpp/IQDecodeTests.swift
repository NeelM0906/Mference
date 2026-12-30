import Foundation
import LlamaCpp
import Metal
import Testing

/// One token times a dense matrix in the codebook formats. The packed kernels
/// must return every bit of the generic ones, and both must match a scalar
/// model on the CPU. All blocks are synthetic. Nothing here loads a model.
@Suite("Metal packed IQ decode", .serialized)
struct IQDecodeTests {
    static let formats = [
        GGML_TYPE_IQ1_S, GGML_TYPE_IQ2_XXS, GGML_TYPE_IQ2_XS, GGML_TYPE_IQ2_S, GGML_TYPE_IQ3_XXS, GGML_TYPE_IQ3_S,
    ]

    /// Rows per SIMD group and SIMD groups per threadgroup. Neither may change a bit.
    private static let geometries = [(nr0: 8, nsg: 4), (nr0: 4, nsg: 4), (nr0: 4, nsg: 8), (nr0: 3, nsg: 1)]

    nonisolated(unsafe) private static let kernels = Result { try Kernels() }

    /// Every codebook index with every sign pattern, and every block scale. Each
    /// token lights one chunk of 32 columns, so a single lane carries the result
    /// and the reduction cannot hide a different order.
    @Test(arguments: IQDecodeTests.formats)
    func everyCodebookEntryMatchesTheScalarModel(_ type: ggml_type) throws {
        let kernels = try Self.kernels.get()
        guard kernels.supported else { return }
        let weights = codebookBlocks(type)
        let shape = Shape(k: 1_024, rows: weights.count / 4 / blockBytes(type), tokens: 32)
        let input = oneLanePerToken(shape)
        let expected = try model(type, shape, weights, input)
        let generic = try kernels.run(type, shape, weights, input)
        expectSameBits(generic, expected, "generic \(name(type)) against the scalar model")
        for (nr0, nsg) in Self.geometries {
            let packed = try kernels.run(type, shape, weights, input, packed: (nr0, nsg))
            expectSameBits(packed, expected, "packed \(name(type)), \(nr0) rows, \(nsg) SIMD groups")
        }
    }

    /// Lanes that add up several chunks, with a short last step.
    @Test(arguments: IQDecodeTests.formats, [768, 1_536, 1_792, 2_304, 6_656])
    func partialSumsMatchTheScalarModel(_ type: ggml_type, _ k: Int) throws {
        let kernels = try Self.kernels.get()
        guard kernels.supported else { return }
        let shape = Shape(k: k, rows: 45, tokens: 32)
        let weights = randomBlocks(type, count: k / 256 * shape.rows, seed: 3)
        let input = oneLanePerToken(shape)
        let expected = try model(type, shape, weights, input)
        expectSameBits(try kernels.run(type, shape, weights, input), expected, "generic \(name(type)), \(k) columns")
        expectSameBits(try kernels.run(type, shape, weights, input, packed: (8, 4)), expected,
                       "packed \(name(type)), \(k) columns")
    }

    /// Dense activations, where every lane contributes. The rows end inside a
    /// SIMD group, between groups and after a single row.
    @Test(arguments: IQDecodeTests.formats)
    func denseActivationsMatchTheGenericKernel(_ type: ggml_type) throws {
        let kernels = try Self.kernels.get()
        guard kernels.supported else { return }
        for (k, rows) in [(256, 33), (512, 40), (1_024, 1), (1_280, 31), (1_536, 65), (1_792, 35), (2_304, 77),
                          (4_096, 512), (5_120, 129), (6_144, 100), (6_656, 1_003), (10_240, 64), (17_408, 95),
                          (19_968, 260)] {
            let shape = Shape(k: k, rows: rows)
            let weights = randomBlocks(type, count: k / 256 * rows, seed: UInt32(k + rows))
            for input in [noise(k, seed: 11), unevenActivations(k)] {
                let expected = try kernels.run(type, shape, weights, input)
                for (nr0, nsg) in Self.geometries {
                    let packed = try kernels.run(type, shape, weights, input, packed: (nr0, nsg))
                    expectSameBits(packed, expected, "\(name(type)) \(k)x\(rows), \(nr0) rows, \(nsg) SIMD groups")
                }
            }
        }
    }

    /// The smallest normal activations, whose sums can flush to zero on the way,
    /// and the largest ones the packed kernels allow.
    @Test(arguments: IQDecodeTests.formats, [-126, -118, 103])
    func extremeActivationsMatchTheGenericKernel(_ type: ggml_type, _ exponent: Int) throws {
        let kernels = try Self.kernels.get()
        guard kernels.supported else { return }
        let shape = Shape(k: 1_024, rows: 256)
        let weights = randomBlocks(type, count: 4 * shape.rows, seed: 31)
        let input = noise(shape.k, seed: 37).map {
            Float(sign: .plus, exponent: exponent, significand: $0 < 0 ? $0 - 1 : $0 + 1)
        }
        let expected = try kernels.run(type, shape, weights, input)
        expectSameBits(try kernels.run(type, shape, weights, input, packed: (8, 4)), expected,
                       "\(name(type)), activations near 2^\(exponent)")
    }

    /// Mixed signed zeros across tokens, with one nonzero token as a control.
    @Test(arguments: IQDecodeTests.formats)
    func mixedSignedZerosMatchTheGenericKernel(_ type: ggml_type) throws {
        let kernels = try Self.kernels.get()
        guard kernels.supported else { return }
        let shape = Shape(k: 1_024, rows: 35, tokens: 4)
        var weights = randomBlocks(type, count: shape.k / 256 * shape.rows, seed: 41)
        let size = blockBytes(type)
        for block in stride(from: 0, to: weights.count / size, by: 9) {
            weights[block * size] = 0x00
            weights[block * size + 1] = 0x80
        }
        let tokens: [[Float]] = [
            Array(repeating: -0.0, count: shape.k),
            (0..<shape.k).map { $0 % 2 == 0 ? 0.0 : -0.0 },
            (0..<shape.k).map { $0 % 32 == 31 ? 0.0 : -0.0 },
            noise(shape.k, seed: 43),
        ]
        let input = tokens.flatMap { $0 }
        let expected = try kernels.run(type, shape, weights, input)
        for (nr0, nsg) in Self.geometries {
            let packed = try kernels.run(type, shape, weights, input, packed: (nr0, nsg))
            expectSameBits(packed, expected, "\(name(type)) mixed signed zeros, \(nr0) rows, \(nsg) SIMD groups")
        }
    }

    /// Several tokens and batches, with a weight per batch or one for all.
    @Test(arguments: IQDecodeTests.formats)
    func batchesReadTheirOwnWeightsAndActivations(_ type: ggml_type) throws {
        let kernels = try Self.kernels.get()
        guard kernels.supported else { return }
        for shape in [Shape(k: 1_024, rows: 19, tokens: 3, batches: 2, weightBatches: 2),
                      Shape(k: 1_280, rows: 37, tokens: 2, batches: 4, weightBatches: 2)] {
            let weights = randomBlocks(type, count: shape.k / 256 * shape.rows * shape.weightBatches, seed: 17)
            let input = noise(shape.k * shape.tokens * shape.batches, seed: 19)
            let expected = try kernels.run(type, shape, weights, input)
            expectSameBits(try kernels.run(type, shape, weights, input, packed: (8, 4)), expected,
                           "\(name(type)), \(shape)")
        }
    }

    /// The engine's own dispatch. Slices of 64 rows are too short for the packed
    /// kernels, so they give the generic result whichever path the full matrix
    /// takes. The last two shapes must stay generic: one splits its rows over
    /// lanes, the other has too few rows.
    @Test(arguments: [
        (GGML_TYPE_IQ1_S, 6_656, 19_968), (GGML_TYPE_IQ2_XXS, 19_968, 6_656), (GGML_TYPE_IQ2_XS, 4_096, 6_656),
        (GGML_TYPE_IQ2_S, 6_656, 4_096), (GGML_TYPE_IQ3_XXS, 6_656, 20_032), (GGML_TYPE_IQ3_S, 5_120, 17_408),
        (GGML_TYPE_IQ3_S, 17_408, 5_120), (GGML_TYPE_IQ2_S, 512, 8_192), (GGML_TYPE_IQ3_S, 6_656, 256),
    ])
    func projectionsMatchTheirGenericSlices(_ type: ggml_type, _ k: Int, _ rows: Int) throws {
        let device = try #require(MTLCreateSystemDefaultDevice())
        guard device.supportsFamily(.apple7) else { return }
        llama_backend_init()
        let gpu = try #require(ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_GPU, nil))
        defer { ggml_backend_free(gpu) }
        let slices = stride(from: 0, to: rows, by: 64).map { ($0, min(64, rows - $0)) }
        let ctx = try #require(ggml_init(.init(
            mem_size: (4 + 2 * slices.count) * ggml_tensor_overhead() + ggml_graph_overhead(),
            mem_buffer: nil, no_alloc: true)))
        defer { ggml_free(ctx) }
        let rowBytes = ggml_row_size(type, Int64(k))
        let w = try #require(ggml_new_tensor_2d(ctx, type, Int64(k), Int64(rows)))
        let x = try #require(ggml_new_tensor_1d(ctx, GGML_TYPE_F32, Int64(k)))
        let full = try #require(ggml_mul_mat(ctx, w, x))
        let parts = try slices.map { start, count in
            let part = try #require(ggml_view_2d(ctx, w, Int64(k), Int64(count), rowBytes, start * rowBytes))
            return try #require(ggml_mul_mat(ctx, part, x))
        }
        let graph = try #require(ggml_new_graph(ctx))
        for node in [full] + parts { ggml_build_forward_expand(graph, node) }
        let buffer = try #require(ggml_backend_alloc_ctx_tensors(ctx, gpu))
        defer { ggml_backend_buffer_free(buffer) }

        // A prime number of blocks, so the pattern never lines up with a row.
        let blocks = randomBlocks(type, count: 1_021, seed: 23)
        blocks.withUnsafeBytes { raw in
            for start in stride(from: 0, to: rowBytes * rows, by: raw.count) {
                ggml_backend_tensor_set(w, raw.baseAddress, start, min(raw.count, rowBytes * rows - start))
            }
        }
        noise(k, seed: 29).withUnsafeBytes { ggml_backend_tensor_set(x, $0.baseAddress, 0, $0.count) }
        try #require(ggml_backend_graph_compute(gpu, graph) == GGML_STATUS_SUCCESS)

        func values(_ tensor: UnsafeMutablePointer<ggml_tensor>) -> [Float] {
            var result = [Float](repeating: .nan, count: Int(ggml_nelements(tensor)))
            result.withUnsafeMutableBytes { ggml_backend_tensor_get(tensor, $0.baseAddress, 0, $0.count) }
            return result
        }
        let output = values(full)
        expectSameBits(output, parts.flatMap(values), "\(name(type)) \(k)x\(rows)")
        logMetalFixture("iq-decode-\(name(type))-\(k)-\(rows)", [output])
    }

    // MARK: - Kernels

    private struct Shape {
        var k: Int, rows: Int
        var tokens = 1, batches = 1, weightBatches = 1
    }

    /// Runs one entry point the way ggml_metal_op_mul_mat_mv does, from the
    /// shader source in this checkout.
    private final class Kernels {
        let supported: Bool
        private let device: MTLDevice
        private let queue: MTLCommandQueue
        private var library: MTLLibrary?
        private var pipelines: [String: MTLComputePipelineState] = [:]

        /// ggml_metal_kargs_mul_mv
        private struct Arguments {
            var ne00, ne01, ne02: Int32
            var nb00, nb01, nb02, nb03: UInt64
            var ne10, ne11, ne12: Int32
            var nb10, nb11, nb12, nb13: UInt64
            var ne0, ne1, nr0: Int32
            var r2, r3: Int16
        }

        init() throws {
            device = try #require(MTLCreateSystemDefaultDevice())
            queue = try #require(device.makeCommandQueue())
            supported = device.supportsFamily(.apple7)
            guard supported else { return }
            let root = URL(filePath: #filePath).deletingLastPathComponent().deletingLastPathComponent()
                .deletingLastPathComponent().appending(path: "Sources/LlamaCpp/ggml/src")
            let metal = root.appending(path: "ggml-metal"), folder = metal.appending(path: "kernels")
            var seen: Set<String> = []
            let source = try Self.flatten(folder.appending(path: "mul_mv.metal"), [folder, metal, root], &seen)
            let options = MTLCompileOptions()
            options.preprocessorMacros = ["GGML_METAL_HAS_BF16": "1" as NSString]
            library = try device.makeLibrary(source: source, options: options)
        }

        /// Inlines quoted includes like ggml_metal_library_flatten_file.
        private static func flatten(_ file: URL, _ folders: [URL], _ seen: inout Set<String>) throws -> String {
            guard seen.insert(file.path).inserted else { return "" }
            var lines: [String] = []
            for line in try String(contentsOf: file, encoding: .utf8).components(separatedBy: "\n") {
                let text = line.trimmingCharacters(in: .whitespaces)
                if text == "#pragma once" { continue }
                guard text.hasPrefix("#include \"") else {
                    lines.append(line)
                    continue
                }
                let include = text.components(separatedBy: "\"")[1]
                let next = try #require(folders.map { $0.appending(path: include) }
                    .first { FileManager.default.isReadableFile(atPath: $0.path) })
                lines.append(try flatten(next, folders, &seen))
            }
            return lines.joined(separator: "\n")
        }

        private func pipeline(_ name: String, nsg: Int, _ shape: Shape) throws -> MTLComputePipelineState {
            let repeats = shape.batches / shape.weightBatches
            let key = "\(name) \(nsg) \(shape.batches) \(repeats)"
            if let found = pipelines[key] { return found }
            let constants = MTLFunctionConstantValues()
            for (index, value) in [(0, nsg), (2, shape.batches), (3, repeats), (4, 1)] {
                var short = Int16(value)
                constants.setConstantValue(&short, type: .short, index: 600 + index)
            }
            var split = false
            constants.setConstantValue(&split, type: .bool, index: 605)
            let function = try #require(library).makeFunction(name: name, constantValues: constants)
            let result = try device.makeComputePipelineState(function: function)
            // Fewer threads than 32 per group would make the engine fall back.
            #expect(result.threadExecutionWidth == 32 && result.maxTotalThreadsPerThreadgroup >= 32 * nsg, "\(name)")
            print("MF_IQ_DECODE \(name) nsg \(nsg) max threads \(result.maxTotalThreadsPerThreadgroup)")
            pipelines[key] = result
            return result
        }

        func run(_ type: ggml_type, _ shape: Shape, _ weights: [UInt8], _ input: [Float],
                 packed: (nr0: Int, nsg: Int)? = nil) throws -> [Float] {
            let rowBytes = ggml_row_size(type, Int64(shape.k)), nr0 = packed?.nr0 ?? 4, nsg = packed?.nsg ?? 2
            try #require(weights.count == rowBytes * shape.rows * shape.weightBatches)
            try #require(input.count == shape.k * shape.tokens * shape.batches)
            let entry = "kernel_mul_mv_\(String(cString: ggml_type_name(type)))_f32\(packed == nil ? "" : "_packed")"
            let pipeline = try pipeline(entry, nsg: nsg, shape)

            // Threadgroup memory: the generic kernels keep their own tables.
            let codebook: [ggml_type.RawValue: (generic: Int, packed: Int)] = [
                GGML_TYPE_IQ1_S.rawValue: (16, 2_048 * 2), GGML_TYPE_IQ2_S.rawValue: (16, 1_024 * 8),
                GGML_TYPE_IQ2_XXS.rawValue: (256 * 8 + 128, 256 * 8), GGML_TYPE_IQ2_XS.rawValue: (512 * 8 + 128, 512 * 8),
                GGML_TYPE_IQ3_XXS.rawValue: (256 * 4 + 128, 256 * 4), GGML_TYPE_IQ3_S.rawValue: (512 * 4, 512 * 4),
            ]
            let table = try #require(codebook[type.rawValue])
            let shared = packed == nil ? table.generic : table.packed + nsg * nr0 * 32 * 4

            var arguments = Arguments(
                ne00: Int32(shape.k), ne01: Int32(shape.rows), ne02: Int32(shape.weightBatches),
                nb00: 0, nb01: UInt64(rowBytes), nb02: UInt64(rowBytes * shape.rows), nb03: UInt64(weights.count),
                ne10: Int32(shape.k), ne11: Int32(shape.tokens), ne12: Int32(shape.batches),
                nb10: 4, nb11: UInt64(shape.k * 4), nb12: UInt64(shape.k * shape.tokens * 4), nb13: UInt64(input.count * 4),
                ne0: Int32(shape.rows), ne1: Int32(shape.tokens), nr0: Int32(nr0),
                r2: Int16(shape.batches / shape.weightBatches), r3: 1)

            // Offsets as small as the kernels allow, and guards around the output.
            // Generic kernels can read through the last nr0 * nsg row tile; pad
            // only their weight buffer with zeroes and keep the packed buffer tight.
            let tile = nr0 * nsg, groupsX = (shape.rows + tile - 1) / tile
            let tailBytes = packed == nil ? (groupsX * tile - shape.rows) * rowBytes : 0
            let count = shape.rows * shape.tokens * shape.batches, guardBits: UInt32 = 0x7FC0_1234
            let w = try #require(device.makeBuffer(length: weights.count + tailBytes + 34, options: .storageModeShared))
            let x = try #require(device.makeBuffer(length: input.count * 4 + 4, options: .storageModeShared))
            let y = try #require(device.makeBuffer(length: (count + 16) * 4, options: .storageModeShared))
            weights.withUnsafeBytes { (w.contents() + 34).copyMemory(from: $0.baseAddress!, byteCount: $0.count) }
            if tailBytes > 0 {
                _ = (w.contents() + 34 + weights.count).initializeMemory(as: UInt8.self, repeating: 0, count: tailBytes)
            }
            input.withUnsafeBytes { (x.contents() + 4).copyMemory(from: $0.baseAddress!, byteCount: $0.count) }
            let output = y.contents().bindMemory(to: UInt32.self, capacity: count + 16)
            output.update(repeating: guardBits, count: count + 16)

            let commands = try #require(queue.makeCommandBuffer())
            let encoder = try #require(commands.makeComputeCommandEncoder())
            encoder.setComputePipelineState(pipeline)
            encoder.setBytes(&arguments, length: MemoryLayout<Arguments>.size, index: 0)
            encoder.setBuffer(w, offset: 34, index: 1)
            encoder.setBuffer(x, offset: 4, index: 2)
            encoder.setBuffer(y, offset: 32, index: 3)
            encoder.setThreadgroupMemoryLength(shared, index: 0)
            encoder.dispatchThreadgroups(
                MTLSize(width: groupsX, height: shape.tokens, depth: shape.batches),
                threadsPerThreadgroup: MTLSize(width: 32, height: nsg, depth: 1))
            encoder.endEncoding()
            commands.commit()
            commands.waitUntilCompleted()
            try #require(commands.status == .completed, "\(entry): \(String(describing: commands.error))")

            let guards = (0..<8).map { output[$0] } + (count + 8..<count + 16).map { output[$0] }
            #expect(guards.allSatisfy { $0 == guardBits }, "\(entry) wrote outside its output")
            return (8..<count + 8).map { Float(bitPattern: output[$0]) }
        }
    }

    // MARK: - Scalar model

    /// The generic kernels in the order their machine code adds, one lane at a
    /// time. ggml's own decoder supplies the signed codebook values.
    private func model(_ type: ggml_type, _ shape: Shape, _ weights: [UInt8], _ input: [Float]) throws -> [Float] {
        let k = shape.k, size = blockBytes(type), rowBytes = k / 256 * size
        let grid = try codebookValues(type, weights)
        var result = [Float](repeating: 0, count: shape.rows * shape.tokens)
        for token in 0..<shape.tokens {
            let y = Array(input[token * k..<(token + 1) * k])
            let lit = (0..<k / 32).filter { chunk in y[chunk * 32..<chunk * 32 + 32].contains { $0 != 0 } }
            try #require(Set(lit.map { $0 % 32 }).count <= 1, "The model needs all activations in one lane")
            for row in 0..<shape.rows {
                var sum: Float = 0
                for chunk in lit {
                    let start = row * k + chunk * 32
                    sum = add(type, Array(weights[row * rowBytes + chunk / 8 * size..<row * rowBytes + (chunk / 8 + 1) * size]),
                              chunk % 8, Array(grid[start..<start + 32]), Array(y[chunk * 32..<chunk * 32 + 32]), to: sum)
                }
                let factor: Float = type == GGML_TYPE_IQ1_S || type == GGML_TYPE_IQ3_S ? 1 :
                    type == GGML_TYPE_IQ3_XXS ? 0.5 : 0.25
                result[token * shape.rows + row] = sum * factor
            }
        }
        return result
    }

    private func add(_ type: ggml_type, _ block: [UInt8], _ ib: Int, _ grid: [Float], _ y: [Float], to total: Float) -> Float {
        let d = Float(Float16(bitPattern: UInt16(block[0]) | UInt16(block[1]) << 8))
        let q = Array(block[2...])
        /// The products of the columns in `order`, each rounded, then added one by one.
        func sum(_ order: [Int]) -> Float {
            order.dropFirst().reduce(y[order[0]] * grid[order[0]]) { $0 + y[$1] * grid[$1] }
        }
        let paired = (0..<4).flatMap { group in [0, 4, 1, 5, 2, 6, 3, 7].map { group * 8 + $0 } }
        switch type {
        case GGML_TYPE_IQ2_XXS, GGML_TYPE_IQ3_XXS:
            let two = type == GGML_TYPE_IQ2_XXS
            let scale = (0.5 + Float(q[two ? 8 * ib + 7 : 67 + 4 * ib] >> 4)) * d
            return total.addingProduct(scale, sum(two ? Array(0..<32) : paired))
        case GGML_TYPE_IQ2_XS, GGML_TYPE_IQ2_S:
            let scale = q[(type == GGML_TYPE_IQ2_XS ? 64 : 72) + ib]
            let low = sum(Array(0..<16)) * (0.5 + Float(scale & 15))
            return total.addingProduct(low.addingProduct(sum(Array(16..<32)), 0.5 + Float(scale >> 4)), d)
        case GGML_TYPE_IQ3_S:
            let scale = Float(1 + 2 * Int(q[104 + ib / 2] >> UInt8(4 * (ib % 2)) & 15)) * d
            return total.addingProduct(scale, sum(paired))
        default:
            let high = Int(q[32 + 2 * ib]) | Int(q[33 + 2 * ib]) << 8
            var result = y.dropFirst().reduce(y[0], +) * (high & 0x8000 != 0 ? -1.125 : -0.875)
            for j in 0..<4 {
                var order = (0..<8).map { 4 * $0 + j }
                if j == 0 { order.swapAt(0, 1) }
                for i in order { result.addProduct(y[i], grid[i]) }
            }
            return total.addingProduct(d * Float(1 + 2 * (high >> 12 & 7)), result)
        }
    }

    /// Signed codebook entries: the CPU decoder's output for unit block scales.
    /// For IQ1_S they are the codes 0, 1 and 2, without the shared offset.
    private func codebookValues(_ type: ggml_type, _ weights: [UInt8]) throws -> [Float] {
        let size = blockBytes(type), blocks = weights.count / size
        var unit = weights
        for start in stride(from: 0, to: unit.count, by: size) {
            unit[start] = 0
            unit[start + 1] = 0x3C
            for ib in 0..<8 {
                switch type {
                case GGML_TYPE_IQ1_S: unit[start + 35 + 2 * ib] &= 0x8F
                case GGML_TYPE_IQ2_XXS: unit[start + 9 + 8 * ib] &= 0x0F
                case GGML_TYPE_IQ2_XS: unit[start + 66 + ib] = 0
                case GGML_TYPE_IQ2_S: unit[start + 74 + ib] = 0
                case GGML_TYPE_IQ3_XXS: unit[start + 69 + 4 * ib] &= 0x0F
                default: unit[start + 106 + ib / 2] = 0
                }
            }
        }
        var values = [Float](repeating: .nan, count: blocks * 256)
        let traits = try #require(ggml_get_type_traits(type))
        let decode = try #require(traits.pointee.to_float)
        unit.withUnsafeBytes { raw in
            values.withUnsafeMutableBufferPointer { decode(raw.baseAddress, $0.baseAddress, Int64($0.count)) }
        }
        if type == GGML_TYPE_IQ1_S {
            // The decoder adds -1 and an offset of 1/8 either way.
            return values.map { ($0 + 1).rounded() }
        }
        let inverse: Float = type == GGML_TYPE_IQ3_S ? 1 : type == GGML_TYPE_IQ3_XXS ? 4 : 8
        return values.map { $0 * inverse }
    }

    // MARK: - Fixtures

    /// Block scales in half: ordinary, negative, subnormal, one and zero.
    private static let scales: [UInt16] = [0x1400, 0x9A3F, 0x0001, 0x03FF, 0x8155, 0x2ABC, 0x3C00, 0x0000, 0x11E1]

    /// Pairs every index with every sign pattern, at changing positions. Every
    /// 4-bit scale also occurs in every chunk of a block.
    private func codebookBlocks(_ type: ggml_type) -> [UInt8] {
        let size = blockBytes(type)
        let count = type == GGML_TYPE_IQ2_S ? 8_192 : type == GGML_TYPE_IQ2_XS ? 2_048 :
            type == GGML_TYPE_IQ1_S || type == GGML_TYPE_IQ3_S ? 4_096 : 1_024
        var bytes = [UInt8](repeating: 0, count: size * count)
        for block in 0..<count {
            let start = block * size, q = start + 2
            func put(_ value: Int, at: Int, bytes width: Int) {
                for i in 0..<width { bytes[at + i] |= UInt8(truncatingIfNeeded: value >> (8 * i)) }
            }
            put(Int(Self.scales[block % Self.scales.count]), at: start, bytes: 2)
            for ib in 0..<8 {
                let chunk = block * 8 + ib, nibble = (block + ib) & 15
                for l in 0..<4 {
                    let group = chunk * 4 + l
                    switch type {
                    case GGML_TYPE_IQ1_S:
                        // The scale and the offset bit fill the top four bits.
                        let index = (chunk + 509 * l) & 2_047, top = l == 0 ? chunk >> 11 : 0
                        put(index & 255, at: q + 4 * ib + l, bytes: 1)
                        put((index >> 8) << (3 * l) | top << 12, at: q + 32 + 2 * ib, bytes: 2)
                    case GGML_TYPE_IQ2_XXS:
                        put((group + group >> 8) & 255, at: q + 8 * ib + l, bytes: 1)
                        put((group >> 8 & 127) << (7 * l) | (l == 0 ? nibble << 28 : 0), at: q + 8 * ib + 4, bytes: 4)
                    case GGML_TYPE_IQ2_XS:
                        put((group + group >> 9) & 511 | (group >> 9 & 127) << 9, at: q + 8 * ib + 2 * l, bytes: 2)
                        if l == 0 { put(block + 37 * ib, at: q + 64 + ib, bytes: 1) }
                    case GGML_TYPE_IQ2_S:
                        let index = (group + group >> 10) & 1_023
                        put(index & 255, at: q + 4 * ib + l, bytes: 1)
                        put((index >> 8) << (2 * l), at: q + 64 + ib, bytes: 1)
                        put(group >> 10 & 255, at: q + 32 + 4 * ib + l, bytes: 1)
                        if l == 0 { put(block + 37 * ib, at: q + 72 + ib, bytes: 1) }
                    case GGML_TYPE_IQ3_XXS:
                        let index = (group + group >> 8) & 255
                        put(index, at: q + 8 * ib + 2 * l, bytes: 1)
                        put((index * 5 + 3) & 255, at: q + 8 * ib + 2 * l + 1, bytes: 1)
                        put((group >> 8 & 127) << (7 * l) | (l == 0 ? nibble << 28 : 0), at: q + 64 + 4 * ib, bytes: 4)
                    default:
                        let index = (group + group >> 9) & 511, other = (index * 5 + 3) & 511
                        put(index & 255, at: q + 8 * ib + 2 * l, bytes: 1)
                        put(other & 255, at: q + 8 * ib + 2 * l + 1, bytes: 1)
                        put((index >> 8 | (other >> 8) << 1) << (2 * l), at: q + 64 + ib, bytes: 1)
                        put(group >> 9 & 255, at: q + 72 + 4 * ib + l, bytes: 1)
                        if l == 0 { put(nibble << (4 * (ib % 2)), at: q + 104 + ib / 2, bytes: 1) }
                    }
                }
            }
        }
        return bytes
    }

    /// After the block scale, every bit pattern is a legal block.
    private func randomBlocks(_ type: ggml_type, count: Int, seed: UInt32) -> [UInt8] {
        let size = blockBytes(type)
        let next = generator(seed)
        var bytes = (0..<size * count).map { _ in UInt8(truncatingIfNeeded: next() >> 8) }
        for block in 0..<count {
            let scale = block % 7 == 6 ? Self.scales[block % Self.scales.count] : UInt16(0x0C00 + next() % 0x1800)
            bytes[block * size] = UInt8(truncatingIfNeeded: scale)
            bytes[block * size + 1] = UInt8(scale >> 8)
        }
        return bytes
    }

    /// Token t has values only in the columns of lane t.
    private func oneLanePerToken(_ shape: Shape) -> [Float] {
        let values = noise(shape.k, seed: 7)
        return (0..<shape.tokens).flatMap { token in
            values.enumerated().map { $0.offset / 32 % 32 == token ? $0.element : 0 }
        }
    }

    private func noise(_ count: Int, seed: UInt32) -> [Float] {
        let next = generator(seed)
        return (0..<count).map { _ in Float(next()) / 8_388_608 - 1 }
    }

    /// Zeros of both signs, subnormals and forty binary orders of magnitude.
    private func unevenActivations(_ count: Int) -> [Float] {
        noise(count, seed: 13).enumerated().map { i, value in
            if i % 7 == 0 { return i % 2 == 0 ? 0 : -0.0 }
            if i % 11 == 0 { return .leastNonzeroMagnitude * Float(i) }
            return Float(sign: .plus, exponent: i % 41 - 20, significand: value)
        }
    }

    /// 24 random bits per call
    private func generator(_ seed: UInt32) -> () -> UInt32 {
        var state = seed
        return {
            state = state &* 1_664_525 &+ 1_013_904_223
            return state >> 8
        }
    }

    private func expectSameBits(_ actual: [Float], _ expected: [Float], _ label: String) {
        // A control without finite, nonzero values would prove nothing.
        #expect(expected.allSatisfy(\.isFinite) && expected.contains { $0 != 0 }, "\(label)")
        #expect(actual.count == expected.count, "\(label)")
        let wrong = zip(actual, expected).enumerated().first { $0.element.0.bitPattern != $0.element.1.bitPattern }
        #expect(wrong == nil, "\(label)")
    }

    private func blockBytes(_ type: ggml_type) -> Int { ggml_row_size(type, 256) }

    private func name(_ type: ggml_type) -> String { String(cString: ggml_type_name(type)) }
}
