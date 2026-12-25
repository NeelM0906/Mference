import Foundation
import Observation

/// Full Disk Access as a chat's mail tools ask for it. macOS applies it only
/// from the next launch, so once the person went to its pane from here, the
/// chat offers "Reopen Mference", as the Mail screen does
/// (`MailInboxModel.needsRelaunchForAccess`).
@MainActor @Observable
public final class MailToolsAccess: PermissionBroker {
    @ObservationIgnored private let broker: any PermissionBroker
    private var visit = SettingsVisit()
    private var isGranted = false

    init(broker: any PermissionBroker) {
        self.broker = broker
    }

    /// The person went to the pane, and Mail still cannot be read.
    public var needsReopen: Bool { visit.happened && !isGranted }

    public func state(of permission: AppPermission) async -> PermissionState { await broker.state(of: permission) }

    public func request(_ permission: AppPermission) async -> PermissionState {
        guard permission == .fullDiskAccess else { return await broker.request(permission) }
        visit.begin()
        let state = await broker.request(permission)
        visit.end()
        isGranted = state == .granted
        return state
    }

    public func openSystemSettings(for permission: AppPermission) async {
        await broker.openSystemSettings(for: permission)
    }

    /// Mference left the foreground: during a request that is the pane
    /// opening, not "Not now".
    public func appResignedActive() { visit.appLeft() }

    /// Mference is in front again. Macs that apply the access at once need no
    /// new launch.
    public func appBecameActive() async {
        guard needsReopen else { return }
        isGranted = await broker.state(of: .fullDiskAccess) == .granted
    }
}
