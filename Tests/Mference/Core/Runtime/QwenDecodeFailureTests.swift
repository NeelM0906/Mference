import Foundation
import Metal
import Testing
@testable import Mference

/// A decode command buffer that Metal fails ends the step with
/// `commandBufferFailed`: no token is read from the stale buffers, the cursor
/// does not move, and the runner refuses to continue or to hand its state to
/// the prefix cache until it is reset.
@Suite struct QwenDecodeFailureTests {

    private static let prompt: [Int32] = (0..<9).map { Int32(($0 * 29 + 3) % 1000 + 1) }

    private struct Toy {
        let dir: URL
        let context: MetalContext
        let runner: RealForwardRunner
        let logits: MTLBuffer

        func prefill() async throws {
            _ = try await runner.prefillChunked(
                tokens: QwenDecodeFailureTests.prompt[...], startPosition: 0, outputMode: .logits,
                config: .production(chunkTokens: 32), into: logits, onProgress: { _ in })
        }

        func decode(_ tokens: [Int32], from start: Int) async throws -> [[UInt16]] {
            var steps: [[UInt16]] = []
            for (i, token) in tokens.enumerated() {
                try await runner.produce(token: token, position: start + i, into: logits)
                steps.append(Array(UnsafeBufferPointer(
                    start: logits.contents().assumingMemoryBound(to: UInt16.self), count: 1024)))
            }
            return steps
        }
    }

    private func makeToy(slotMap: Bool) throws -> Toy {
        let dir = try QwenToySynthetic.write()
        let context = try MetalContext()
        let model = try Model.load(directoryURL: dir, device: context.device, expecting: .qwen36Toy())
        let runner = try RealForwardRunner(
            model: model, context: context, maxContext: 64,
            runtimeConfiguration: RuntimeConfiguration(prefillChunkTokens: 32, forceLogitsHead: true))
        runner.slotMapEnabled = slotMap
        let logits = try #require(context.device.makeBuffer(
            length: model.config.vocabSize * MemoryLayout<Float16>.stride, options: .storageModeShared))
        return Toy(dir: dir, context: context, runner: runner, logits: logits)
    }

    /// Every buffer a step commits, on the CPU-planned path and on the
    /// slot-map path, where an all-hit layer never commits a routed buffer.
    @Test(arguments: [
        (label: "decode embedding", slotMap: false),
        (label: "decode attention", slotMap: false),
        (label: "decode routed", slotMap: false),
        (label: "decode head", slotMap: false),
        (label: "decode attention", slotMap: true),
        (label: "decode slot map", slotMap: true),
    ])
    func failedDecodeBufferEndsTheStep(label: String, slotMap: Bool) async throws {
        let toy = try makeToy(slotMap: slotMap)
        defer { try? FileManager.default.removeItem(at: toy.dir) }
        let runner = toy.runner
        let start = Self.prompt.count
        let tokens: [Int32] = [11, 400, 7]
        try await toy.prefill()
        let expected = try await toy.decode(tokens, from: start)

        runner.reset()
        try await toy.prefill()
        _ = try await toy.decode([11], from: start)
        runner.decodeCommandBufferFails = { $0.label == label }
        await #expect {
            try await runner.produce(token: 400, position: start + 1, into: toy.logits)
        } throws: { error in
            guard case MetalError.commandBufferFailed(let detail) = error else { return false }
            return detail.contains(label)
        }
        runner.decodeCommandBufferFails = nil
        #expect(runner.continuationPosition == start + 1)

        // The failed step already changed recurrent state in place, so nothing
        // may build on it or store it.
        await #expect(throws: PrefillError.self) {
            try await runner.produce(token: 400, position: start + 1, into: toy.logits)
        }
        #expect(throws: PrefillError.self) {
            try runner.prepareForContinuation(expectedPosition: start + 1)
        }
        let state = try PrefixSnapshotRegion(byteCount: runner.prefixRecurrentStateBytes)
        #expect(throws: PrefillError.self) { try runner.capturePrefixRecurrentState(into: state) }

        // A reset recovers: the same tokens give the same bits as before.
        runner.reset()
        try await toy.prefill()
        #expect(try await toy.decode(tokens, from: start) == expected)
    }
}
