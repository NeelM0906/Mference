import Foundation
import Metal

/// The process's one way to create a Metal device.
public enum MetalContext {
    private static func relaxInteractivityWatchdog() {
        #if os(macOS)
        // The AGX driver reads this once, at the first device creation in the
        // process. Without it macOS 26 can kill a long prefill dispatch as
        // impacting interactivity. Overwrite 0 keeps an operator's explicit
        // value, so exporting 0 restores stock behaviour. This relaxes the
        // deadline; it does not guarantee survival.
        setenv("AGX_RELAX_CDM_CTXSTORE_TIMEOUT", "1", 0)
        #endif
    }

    /// Every production device creation goes through here, so the watchdog
    /// default is in place before the driver's one-time environment read.
    public static func makeSystemDefaultDevice() -> MTLDevice? {
        relaxInteractivityWatchdog()
        return MTLCreateSystemDefaultDevice()
    }
}
