import Testing
@testable import MferenceEngine
@testable import MferenceServerCore

@Suite("Server prompt cache arguments") struct ServerPromptCacheArgumentTests {
    private static let gibibyte = UInt64(1) << 30

    @Test func multiPrefixWithAnAutomaticBudgetIsTheDefault() throws {
        let arguments = try ServerArguments.parse([])
        #expect(arguments.promptCacheMode == .multiPrefix)
        #expect(arguments.promptCacheBytes == .auto)
        #expect(ServerArguments.usage.contains("--prompt-cache-bytes"))
        #expect(ServerArguments.usage.contains("multi-prefix"))
    }

    @Test func everyModeAndBudgetParses() throws {
        for mode in ["off", "single-prefix", "multi-prefix"] {
            let arguments = try ServerArguments.parse(["--prompt-cache-mode", mode])
            #expect(arguments.promptCacheMode.rawValue == mode)
        }
        #expect(try ServerArguments.parse(["--prompt-cache-bytes", "0"]).promptCacheBytes
            == .bytes(0))
        #expect(try ServerArguments.parse(["--prompt-cache-bytes", "1073741824"])
            .promptCacheBytes == .bytes(1 << 30))
        #expect(try ServerArguments.parse(["--prompt-cache-bytes", "auto"])
            .promptCacheBytes == .auto)
    }

    @Test func invalidValuesAreRefused() {
        for value in ["-1", "lots", "", "1.5"] {
            #expect(throws: ServerArgumentError.self) {
                _ = try ServerArguments.parse(["--prompt-cache-bytes", value])
            }
        }
        #expect(throws: ServerArgumentError.self) {
            _ = try ServerArguments.parse(["--prompt-cache-mode", "many"])
        }
    }

    @Test func theAutomaticBudgetFollowsPhysicalMemory() {
        #expect(EnginePromptCacheBytes.auto.resolved(physicalMemoryBytes: 8 * Self.gibibyte) == 0)
        #expect(EnginePromptCacheBytes.auto.resolved(physicalMemoryBytes: 16 * Self.gibibyte) == 1 << 30)
        #expect(EnginePromptCacheBytes.auto.resolved(physicalMemoryBytes: 24 * Self.gibibyte) == 3 << 30)
        #expect(EnginePromptCacheBytes.auto.resolved(physicalMemoryBytes: 32 * Self.gibibyte) == 4 << 30)
        #expect(EnginePromptCacheBytes.auto.resolved(physicalMemoryBytes: 256 * Self.gibibyte) == 4 << 30)
        #expect(EnginePromptCacheBytes.bytes(12345).resolved(physicalMemoryBytes: 8 * Self.gibibyte) == 12345)
    }

}
