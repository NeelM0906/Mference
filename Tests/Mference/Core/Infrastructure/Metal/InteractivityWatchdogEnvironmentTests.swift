import Darwin
import Testing

@testable import Mference

/// The AGX driver reads `AGX_RELAX_CDM_CTXSTORE_TIMEOUT` once, at the first
/// Metal device creation in the process, so these tests observe the variable
/// `makeSystemDefaultDevice` leaves behind rather than the driver's reaction.
@Suite(.serialized) struct InteractivityWatchdogEnvironmentTests {
    private static let key = "AGX_RELAX_CDM_CTXSTORE_TIMEOUT"

    private static func read() -> String? {
        guard let raw = getenv(key) else { return nil }
        return String(cString: raw)
    }

    private static func withCleanEnvironment(_ body: () -> Void) {
        let saved = read()
        unsetenv(key)
        defer {
            if let saved {
                setenv(key, saved, 1)
            } else {
                unsetenv(key)
            }
        }
        body()
    }

    #if os(macOS)
    @Test func creatingTheDeviceSetsTheWatchdogRelaxationOnMacOS() {
        Self.withCleanEnvironment {
            #expect(Self.read() == nil)
            _ = MetalContext.makeSystemDefaultDevice()
            #expect(Self.read() == "1")
        }
    }

    @Test func anExplicitOperatorOverrideIsNotOverwritten() {
        Self.withCleanEnvironment {
            setenv(Self.key, "0", 1)
            _ = MetalContext.makeSystemDefaultDevice()
            #expect(Self.read() == "0")
        }
    }
    #else
    @Test func creatingTheDeviceDoesNotSetTheMacOSWatchdogRelaxation() {
        Self.withCleanEnvironment {
            #expect(Self.read() == nil)
            _ = MetalContext.makeSystemDefaultDevice()
            #expect(Self.read() == nil)
        }
    }
    #endif
}
