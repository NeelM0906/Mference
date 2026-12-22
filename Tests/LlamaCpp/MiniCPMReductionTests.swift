import Foundation
import LlamaCpp
import Metal
import Testing

/// Reproduce build_moe_ffn's ordering, including all views before any
/// addition. No real weights or model are used.
@Suite("Metal routed expert reduction", .serialized)
struct MiniCPMReductionTests {
    @Test(arguments: [1, 59, 129])
    func weightingThenAddingMatchesTheUnfusedGraph(_ tokens: Int) throws {
        guard let device = MTLCreateSystemDefaultDevice(), device.supportsFamily(.apple7) else { return }
        llama_backend_init()
        let gpu = try #require(ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_GPU, nil))
        defer { ggml_backend_free(gpu) }
        let metal = try #require(ggml_backend_get_default_buffer_type(gpu))
        let eligible = ["Apple M1", "Apple M2", "Apple M3", "Apple M4"].contains {
            device.name == $0 || device.name.hasPrefix($0 + " ")
        } && ProcessInfo.processInfo.environment["GGML_METAL_FUSION_DISABLE"] == nil
        let width = 2048, routes = 16
        var seed: UInt32 = 197
        func next() -> Float {
            seed = seed &* 1_664_525 &+ 1_013_904_223
            return Float(seed >> 8) / 16_777_216
        }

        var weights = [Float](repeating: 0, count: tokens * routes)
        var x = [Float](repeating: 0, count: weights.count * width)
        for t in 0..<tokens {
            for e in 0..<routes {
                let route = t * routes + e
                weights[route] = t == 0 ? ([1, 8, 15].contains(e) ? Float(1).nextUp : 1) : next() / 8
                for i in 0..<width {
                    let j = route * width + i
                    if t == 0 {
                        // A fused multiply-add leaves a nonzero remainder in
                        // each cancelling pair. Also expose reassociation and
                        // starting at +0 instead of the actual first product.
                        let first = (i / 5) % 14
                        switch i % 5 {
                        case 0: x[j] = e == 0 ? -1 : e == 1 ? 0x1.fffffcp-1 : 0
                        case 1: x[j] = e == 7 ? -1 : e == 8 ? 0x1.fffffcp-1 : 0
                        case 2: x[j] = e == 14 ? -1 : e == 15 ? 0x1.fffffcp-1 : 0
                        case 3: x[j] = e == first ? 0x1p25 : e == first + 1 ? 1 : e == first + 2 ? -0x1p25 : 0
                        default: x[j] = -0.0
                        }
                    } else if e == 3 {
                        x[j] = x[j - width] // repeated expert with a different weight
                    } else if e != 5 && t != tokens - 1 {
                        x[j] = next() - 0.5 // skipped experts and one empty token stay zero
                    }
                }
            }
        }

        var reference = [Float](repeating: 0, count: tokens * width)
        for t in 0..<tokens {
            for e in 0..<routes {
                let route = t * routes + e
                for i in 0..<width {
                    let product = x[route * width + i] * weights[route]
                    let index = t * width + i
                    reference[index] = e == 0 ? product : reference[index] + product
                }
            }
        }

        func run(exposeProduct: Bool) throws -> [Float] {
            let ctx = try #require(ggml_init(.init(mem_size: 40 * ggml_tensor_overhead() + ggml_graph_overhead(),
                                                 mem_buffer: nil, no_alloc: true)))
            defer { ggml_free(ctx) }
            let a = try #require(ggml_new_tensor_3d(ctx, GGML_TYPE_F32, Int64(width), Int64(routes), Int64(tokens)))
            let b = try #require(ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 1, Int64(routes), Int64(tokens)))
            ggml_set_input(a)
            ggml_set_input(b)
            ggml_set_output(b) // keep the weights live through the last addition
            let graph = try #require(ggml_new_graph(ctx))
            let product = try #require(ggml_mul(ctx, a, b))
            if exposeProduct { ggml_set_output(product) }
            ggml_build_forward_expand(graph, product)
            var views = [UnsafeMutablePointer<ggml_tensor>]()
            for e in 0..<routes {
                let view = try #require(ggml_view_2d(ctx, product, Int64(width), Int64(tokens),
                                                    product.pointee.nb.2, e * product.pointee.nb.1))
                views.append(view)
                ggml_build_forward_expand(graph, view)
            }
            var out = views[0]
            for rhs in views.dropFirst() {
                out = try #require(ggml_add(ctx, out, rhs))
                ggml_build_forward_expand(graph, out)
            }
            ggml_set_output(out)
            try #require(ggml_graph_n_nodes(graph) == 32)
            let allocator = try #require(ggml_gallocr_new(metal))
            defer { ggml_gallocr_free(allocator) }
            try #require(ggml_gallocr_reserve(allocator, graph))
            try #require(ggml_gallocr_alloc_graph(allocator, graph))
            try #require(a.pointee.data == product.pointee.data)
            try #require(a.pointee.data != out.pointee.data)
            x.withUnsafeBytes { ggml_backend_tensor_set(a, $0.baseAddress, 0, $0.count) }
            weights.withUnsafeBytes { ggml_backend_tensor_set(b, $0.baseAddress, 0, $0.count) }
            try #require(ggml_backend_graph_compute(gpu, graph) == GGML_STATUS_SUCCESS)

            // The last ADD is the final user of this slab. In the forced
            // reference the exposed product must be written. On a supported
            // GPU the fused path must leave the original input bits in place.
            var probe: Float = .nan
            ggml_backend_tensor_get(product, &probe, width * MemoryLayout<Float>.stride, MemoryLayout<Float>.stride)
            let expected = exposeProduct || !eligible ? x[width] * weights[1] : x[width]
            #expect(probe.bitPattern == expected.bitPattern)
            var result = [Float](repeating: .nan, count: tokens * width)
            result.withUnsafeMutableBytes { ggml_backend_tensor_get(out, $0.baseAddress, 0, $0.count) }
            return result
        }

        let ordinary = try run(exposeProduct: true)
        let fused = try run(exposeProduct: false)
        let mismatch = fused.indices.first { i in
            fused[i].bitPattern != ordinary[i].bitPattern || fused[i].bitPattern != reference[i].bitPattern
        }
        #expect(mismatch == nil, "First differing output at \(String(describing: mismatch))")
        logMetalFixture("routed-mini-reduce-\(tokens)", [fused])
    }
}
