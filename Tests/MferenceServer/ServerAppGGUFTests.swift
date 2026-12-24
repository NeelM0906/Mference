import Testing
import Mference
import MferenceEngine
@testable import MferenceServerCore

@Suite struct ServerAppGGUFTests {
    @Test func usesTheAppMemoryPolicyForBothDiscoveryAndLoad() throws {
        let args = try ServerArguments.parse(["--app-gguf", "--library", "/models"])
        var expected = EngineLoadOptions.standardApp
        expected.nativeMaxContext = ServerArguments.defaultMaxContext
        #expect(args.engineLoadOptions(environment: [:]) == expected)
        #expect(args.library?.roots == ["/models"])
        #expect(ServerArguments.usage.contains("--app-gguf"))
    }

    @Test func overridesDoNotResetTheAppPolicy() throws {
        let args = try ServerArguments.parse([
            "--library", "--prompt-cache-mode", "off", "--prompt-cache-bytes", "0",
            "--verify", "full-sha256", "--app-gguf", "--kv-reserve", "--prefill-chunk", "256",
        ])
        var expected = EngineLoadOptions.standardApp
        expected.nativeMaxContext = ServerArguments.defaultMaxContext
        expected.promptCacheMode = .off
        expected.promptCacheBytes = .bytes(0)
        expected.integrityPolicy = .fullSha256
        expected.reserveFullKV = true
        expected.prefillChunkTokens = 256
        expected.draftDecoding = .off
        #expect(args.engineLoadOptions(environment: [ServerArguments.draftDecodingEnvironmentKey: "off"]) == expected)
    }

    @Test func fixedAndDefaultLimitsStayIndependent() throws {
        let original = try ServerArguments.parse(["--library"])
        #expect(original.engineLoadOptions(environment: [:]) == EngineLoadOptions())
        let explicit = try ServerArguments.parse(["--library", "--max-context", "8192"])
        #expect(explicit.engineLoadOptions(environment: [:]) ==
            EngineLoadOptions(nativeMaxContext: 8192, ggufMaxContext: 8192))
    }

    @Test(arguments: [
        ["--model", "m.gturbo", "--app-gguf"],
        ["--app-gguf", "--library", "--max-context", "8192"],
        ["--library", "--max-context", "max", "--app-gguf"],
    ])
    func rejectsAmbiguousLimitsAndNonLibraryUse(_ flags: [String]) {
        #expect(throws: ServerArgumentError.self) { _ = try ServerArguments.parse(flags) }
    }
}
