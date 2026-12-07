import AppKit

/// Apple Mail itself: whether it runs (it is what downloads new mail) and
/// opening it.
public protocol MailAppControlling: Sendable {
    @MainActor func isRunning() -> Bool
    /// Opens Mail behind Mference (fetching mail; the person stays put).
    @MainActor func open()
    /// Opens Mail in front, for the person to work in it (adding an account).
    @MainActor func openInFront()
}

/// The Mail app on this Mac.
public struct SystemMailApp: MailAppControlling {
    public static let bundleIdentifier = "com.apple.mail"

    public init() {}

    @MainActor public func isRunning() -> Bool {
        !NSRunningApplication.runningApplications(withBundleIdentifier: Self.bundleIdentifier).isEmpty
    }

    /// Opens Mail behind Mference, so the person stays where they are.
    @MainActor public func open() { open(activates: false) }

    /// Opens Mail in front: the person works in it (adds an account), and
    /// coming back to Mference looks again.
    @MainActor public func openInFront() { open(activates: true) }

    @MainActor private func open(activates: Bool) {
        guard let url = NSWorkspace.shared.urlForApplication(withBundleIdentifier: Self.bundleIdentifier) else { return }
        let configuration = NSWorkspace.OpenConfiguration()
        configuration.activates = activates
        NSWorkspace.shared.openApplication(at: url, configuration: configuration)
    }
}

/// Previews and tests: Mail is running or not, and opening it does nothing.
public struct FixedMailApp: MailAppControlling {
    public var running: Bool

    public init(running: Bool = true) {
        self.running = running
    }

    @MainActor public func isRunning() -> Bool { running }
    @MainActor public func open() {}
    @MainActor public func openInFront() {}
}
