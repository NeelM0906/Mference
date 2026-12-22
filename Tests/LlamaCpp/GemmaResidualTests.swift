import Foundation
import LlamaCpp
import Metal
import Testing

@Suite("Gemma weighted RMS residual", .serialized)
struct GemmaResidualTests {
    @Test(arguments: [3_836, 3_840, 3_844])
    func bothOutputsMatchSeparateDispatches(_ width: Int) throws {
        guard let device = MTLCreateSystemDefaultDevice(), device.supportsFamily(.apple7) else { return }
        llama_backend_init()
        let gpu = try #require(ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_GPU, nil))
        defer { ggml_backend_free(gpu) }
        let supported = ["Apple M1", "Apple M2", "Apple M3", "Apple M4"].contains {
            device.name == $0 || device.name.hasPrefix($0 + " ")
        } && ProcessInfo.processInfo.environment["GGML_METAL_FUSION_DISABLE"] == nil
        var seed: UInt32 = 391
        func randomRow(_ factor: Float) -> [Float] {
            (0..<width).map { _ in
                seed = seed &* 1_664_525 &+ 1_013_904_223
                return (Float(seed >> 8) / 16_777_216 - 0.5) * factor
            }
        }
        let data = [randomRow(4), randomRow(2), randomRow(0.75), randomRow(1)]
        let epsA: Float = 1e-6, epsB: Float = 1e-4

        func run(scaled: Bool, reference: Bool) throws -> [[Float]] {
            let ctx = try #require(ggml_init(.init(mem_size: 24 * ggml_tensor_overhead() + ggml_graph_overhead(),
                                                  mem_buffer: nil, no_alloc: true)))
            defer { ggml_free(ctx) }
            let x = try #require(ggml_new_tensor_1d(ctx, GGML_TYPE_F32, Int64(width)))
            let w = try #require(ggml_dup_tensor(ctx, x))
            let skip = try #require(ggml_dup_tensor(ctx, x))
            let post = try #require(ggml_dup_tensor(ctx, x))
            let layerScale = try #require(ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 1))

            let a = try #require(ggml_rms_norm(ctx, x, epsA))
            let weighted = try #require(ggml_mul(ctx, a, w))
            // Reverse the two operands to force the existing weighted-norm-plus-add
            // dispatch. Both inputs have the same shape. The long fusion is directional.
            let sum = try #require(ggml_add(ctx, reference ? skip : weighted, reference ? weighted : skip))
            var residual = sum
            if scaled {
                residual = try #require(ggml_mul(ctx, sum, layerScale))
                if reference { ggml_set_output(sum) }
            }
            let next = try #require(ggml_rms_norm(ctx, residual, epsB))
            let output = try #require(ggml_mul(ctx, next, post))
            // A later consumer still needs the residual after the second norm.
            let late = try #require(ggml_add(ctx, residual, x))
            let graph = try #require(ggml_new_graph(ctx))
            for node in [output, late] {
                ggml_set_output(node)
                ggml_build_forward_expand(graph, node)
            }
            let buffer = try #require(ggml_backend_alloc_ctx_tensors(ctx, gpu))
            defer { ggml_backend_buffer_free(buffer) }
            for (tensor, values) in zip([x, w, skip, post], data) {
                values.withUnsafeBytes { ggml_backend_tensor_set(tensor, $0.baseAddress, 0, $0.count) }
            }
            var scalar: Float = 1.06235
            ggml_backend_tensor_set(layerScale, &scalar, 0, MemoryLayout<Float>.size)
            var probe = Float.nan
            ggml_backend_tensor_set(sum, &probe, 0, MemoryLayout<Float>.size)
            try #require(ggml_backend_graph_compute(gpu, graph) == GGML_STATUS_SUCCESS)
            if scaled {
                // Separate allocations keep the unscaled sum observable. Only the
                // six-node dispatch skips the intermediate write.
                probe = 0
                ggml_backend_tensor_get(sum, &probe, 0, MemoryLayout<Float>.size)
                #expect(probe.isNaN == (!reference && supported && width == 3_840))
            }
            return [residual, output, late].map { tensor in
                var row = [Float](repeating: .nan, count: width)
                row.withUnsafeMutableBytes { ggml_backend_tensor_get(tensor, $0.baseAddress, 0, $0.count) }
                return row
            }
        }

        var matrices: [[Float]] = []
        for scaled in [false, true] {
            let reference = try run(scaled: scaled, reference: true)
            let actual = try run(scaled: scaled, reference: false)
            for row in actual.indices {
                let mismatch = actual[row].indices.first {
                    !actual[row][$0].isFinite || actual[row][$0].bitPattern != reference[row][$0].bitPattern
                }
                #expect(mismatch == nil, "Changed RMS result in row \(row), scaled \(scaled)")
            }
            matrices += actual
        }
        logMetalFixture("gemma-residual-\(width)", matrices)
    }
}
