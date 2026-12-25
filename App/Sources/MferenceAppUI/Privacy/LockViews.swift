import MferenceAppCore
import MferenceDesign
import SwiftUI

/// Shown instead of the window's content while Mference is locked
/// (owner-approved board, 2026-12-24). Holds nothing of the person's.
struct LockScreen: View {
    static let tryAgain = "That didn't work. Try again with Touch ID or your Mac password."

    let lock: AppLock

    var body: some View {
        VStack(spacing: MFSpacing.xl) {
            Image(systemName: "touchid")
                .font(.system(size: LockMetrics.icon))
                .frame(width: LockMetrics.tile, height: LockMetrics.tile)
                .background(RoundedRectangle(cornerRadius: MFRadius.window).fill(MFColor.onInk.opacity(LockMetrics.tileOpacity)))
                .accessibilityHidden(true)
            VStack(spacing: MFSpacing.m) {
                Text("Mference is locked")
                    .font(MFFont.largeTitle)
                    .accessibilityAddTraits(.isHeader)
                Text(lock.needsAnotherTry ? Self.tryAgain : "Use Touch ID or your Mac password to open it.")
                    .font(MFFont.body)
                    .foregroundStyle(MFColor.accentFill)
                    .multilineTextAlignment(.center)
            }
            Button("Unlock") { Task { await lock.unlock() } }
                .buttonStyle(UnlockButtonStyle())
                .keyboardShortcut(.defaultAction)
                .disabled(lock.isAsking)
        }
        .foregroundStyle(MFColor.onInk)
        .padding(MFSpacing.xxl)
        .frame(maxWidth: .infinity, maxHeight: .infinity)
        .background(MFColor.accentStrong)
        .onChange(of: lock.needsAnotherTry) { _, again in
            if again { AccessibilityNotification.Announcement(Self.tryAgain).post() }
        }
        // The same dark green day and night.
        .environment(\.colorScheme, .light)
    }

    private struct UnlockButtonStyle: ButtonStyle {
        @Environment(\.isEnabled) private var isEnabled

        func makeBody(configuration: Configuration) -> some View {
            configuration.label
                .font(MFFont.bodyEmphasis)
                .foregroundStyle(MFColor.accentStrong)
                .padding(.horizontal, MFSpacing.xl)
                .frame(minHeight: LockMetrics.button)
                .background(Capsule().fill(MFColor.onInk))
                .contentShape(Capsule())
                .opacity(!isEnabled ? LockMetrics.disabled : configuration.isPressed ? LockMetrics.pressed : 1)
        }
    }
}

/// Settings › Privacy: the lock's switch and its idle time.
struct AppLockSettings: View {
    static let reach = """
        It also covers ⌥Space, the menu bar item and “Ask Mference” in other apps. A running errand stops at its next \
        question until you unlock.
        """
    static let limits = "This hides Mference. It does not encrypt your files. FileVault does that."
    static let noPassword = "Your account on this Mac has no password, so the lock can't protect anything. Set one in System Settings first."

    let lock: AppLock
    /// Read again when the person comes back from System Settings.
    @State private var canAsk: Bool

    init(lock: AppLock) {
        self.lock = lock
        _canAsk = State(initialValue: lock.canAsk)
    }

    var body: some View {
        VStack(alignment: .leading, spacing: MFSpacing.l) {
            Text("App lock")
                .font(MFFont.title)
                .foregroundStyle(MFColor.ink)
                .accessibilityAddTraits(.isHeader)
            MFCard {
                MFListRow("Lock Mference", subtitle: "Ask for Touch ID or your Mac password when it opens") {
                    // It flips once the person has confirmed.
                    Toggle("Lock Mference", isOn: Binding(get: { lock.isOn }, set: { on in Task { await lock.setOn(on) } }))
                        .toggleStyle(.mf)
                        .labelsHidden()
                        .disabled(lock.isAsking || !lock.isOn && !canAsk)
                }
                MFListRow("Lock again after") {
                    Picker("Lock again after", selection: Binding(get: { lock.idleMinutes }, set: { lock.setIdleMinutes($0) })) {
                        ForEach(AppLock.idleChoices, id: \.self) { Text(Self.title(minutes: $0)).tag($0) }
                    }
                    .labelsHidden()
                    .fixedSize()
                    .disabled(!lock.isOn)
                }
            }
            VStack(alignment: .leading, spacing: MFSpacing.m) {
                if !canAsk { Text(Self.noPassword) }
                Text(Self.reach)
                Text(Self.limits)
            }
            .font(MFFont.callout)
            .foregroundStyle(MFColor.secondary)
            .fixedSize(horizontal: false, vertical: true)
        }
        .onReceive(NotificationCenter.default.publisher(for: NSApplication.didBecomeActiveNotification)) { _ in
            canAsk = lock.canAsk
        }
    }

    static func title(minutes: Int) -> String {
        switch minutes {
        case 0: "Only when it opens"
        case 1: "1 minute away"
        case 60: "1 hour away"
        default: "\(minutes) minutes away"
        }
    }
}

enum LockMetrics {
    static let tile: CGFloat = 72
    static let tileOpacity = 0.12
    static let icon: CGFloat = 38
    static let button: CGFloat = 44
    static let pressed = 0.85
    static let disabled = 0.5
}
