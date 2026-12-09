import Foundation

/// What the app runs on: the real services, or (debug builds only) the UI
/// harness's fake ones. Release builds have no harness case and never read
/// the harness variable; `Scripts/bundle.sh` checks the release executable
/// does not contain its name.
public enum AppLaunchMode: Equatable, Sendable {
    case live
    #if DEBUG
    /// The real app UI over `AppServices.uiHarness(fixture:)`: a scripted
    /// engine, in-memory stores, no model, no network (App/docs/UI_HARNESS.md).
    case uiHarness(fixture: URL)
    #endif

    /// The mode `environment` asks for.
    public static func current(environment: [String: String] = ProcessInfo.processInfo.environment) -> AppLaunchMode {
        #if DEBUG
        if let fixture = UIHarness.fixtureDirectory(environment: environment) { return .uiHarness(fixture: fixture) }
        #endif
        return .live
    }
}
