import Testing
@testable import Mference

/// Defaults follow llama.cpp's built-in preset (`common/common.h`).
@Suite struct GenerationConfigTests {
    @Test func defaultsMatchLlamaFallbackPreset() throws {
        let c = GenerationConfig()
        try c.validate()
        #expect(c.temperature == 0.8 && c.topK == 40 && c.topP == 0.95 && c.minP == 0.05)
        #expect(c.repetitionPenalty == 1 && c.presencePenalty == 0 && c.frequencyPenalty == 0)
        #expect(c.repeatLastN == 64)
    }

    @Test func outOfRangeParametersAreRejected() throws {
        for value: Float in [-2, 0, 2] { try GenerationConfig(presencePenalty: value).validate() }
        for value: Float in [-2.1, 2.1, .nan] {
            #expect(throws: GenerationConfigError.self) { try GenerationConfig(presencePenalty: value).validate() }
        }
        for value: Float in [0, 0.05, 0.5, 1] { try GenerationConfig(minP: value).validate() }
        for value: Float in [-0.01, 1.01, .nan] {
            #expect(throws: GenerationConfigError.self) { try GenerationConfig(minP: value).validate() }
        }
    }
}
