import Testing
import Mference
import MferenceEngine
@testable import MferenceServerCore

@Suite struct ServerAppGGUFTests {
    @Test func usesTheAppMemoryPolicyForBothDiscoveryAndLoad() throws {
        let args = try ServerArguments.parse(["--app-gguf", "--library", "/models"])
        let expected = EngineLoadOptions.standardApp
        #expect(args.engineLoadOptions(environment: [:]) == expected)
        #expect(args.library.roots == ["/models"])
        #expect(ServerArguments.usage.contains("--app-gguf"))
    }

    @Test func overridesDoNotResetTheAppPolicy() throws {
        let args = try ServerArguments.parse([
            "--library", "--prompt-cache-mode", "off", "--prompt-cache-bytes", "0",
            "--app-gguf",
        ])
        var expected = EngineLoadOptions.standardApp
        expected.promptCacheMode = .off
        expected.promptCacheBytes = .bytes(0)
        expected.draftDecoding = .off
        #expect(args.engineLoadOptions(environment: [ServerArguments.draftDecodingEnvironmentKey: "off"]) == expected)
    }

    @Test func fixedAndDefaultLimitsStayIndependent() throws {
        let original = try ServerArguments.parse(["--library"])
        #expect(original.engineLoadOptions(environment: [:]) == EngineLoadOptions())
        let explicit = try ServerArguments.parse(["--library", "--max-context", "8192"])
        #expect(explicit.engineLoadOptions(environment: [:]) ==
            EngineLoadOptions(ggufMaxContext: 8192))
    }

    @Test(arguments: [
        ["--app-gguf", "--library", "--max-context", "8192"],
        ["--library", "--max-context", "max", "--app-gguf"],
    ])
    func rejectsAmbiguousLimits(_ flags: [String]) {
        #expect(throws: ServerArgumentError.self) { _ = try ServerArguments.parse(flags) }
    }
}
