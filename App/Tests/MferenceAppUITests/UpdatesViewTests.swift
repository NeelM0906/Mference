import Foundation
import MferenceAppCore
@testable import MferenceAppUI
import SwiftUI
import Testing

/// Settings › Updates, first run's question, the app menu's "Check for
/// Updates…" and the "Update ready" notice (App/docs/UPDATES.md section 2),
/// over `FakeUpdateService`.
@MainActor
@Suite struct UpdatesViewTests {
    @Test func statusLineSaysWhyACheckCannotRun() {
        let offline = FakeUpdateService(checkBlockedReason: UpdateService.offlineReason)
        #expect(SettingsView.updateStatusLine(offline) == "Update checks are off while offline mode is on.")
        #expect(SettingsView.updateStatusLine(FakeUpdateService()) == "Not checked yet.")
        #expect(SettingsView.updateStatusLine(FakeUpdateService(status: .checking)) == "Checking…")
        #expect(SettingsView.updateStatusLine(FakeUpdateService(status: .available(version: "0.3.1")))
                == "Mference 0.3.1 is available.")
        #expect(SettingsView.updateStatusLine(FakeUpdateService(status: .failed("The feed could not be read.")))
                == "The feed could not be read.")
        let checked = FakeUpdateService(status: .upToDate, lastCheck: Date().addingTimeInterval(-7200))
        let line = SettingsView.updateStatusLine(checked)
        #expect(line.hasPrefix("You have the newest version. Last checked "), "\(line)")
    }

    @Test func menuItemChecksOrOpensSettingsWhenItCannot() {
        let shell = ShellModel(selection: .chat, defaults: nil)
        let updates = FakeUpdateService()
        ShellCommands.checkForUpdates(updates, shell: shell)
        #expect(updates.checks == 1 && shell.selection == .chat)

        let offline = FakeUpdateService(checkBlockedReason: UpdateService.offlineReason)
        ShellCommands.checkForUpdates(offline, shell: shell)
        #expect(offline.checks == 0)
        #expect(shell.selection == .settings && shell.settingsPane == .updates)
    }

    @Test func readyNoticeShowsOnlyForAWaitingRelaunch() {
        #expect(!UpdateReadyNotice.shows(nil))
        #expect(!UpdateReadyNotice.shows(FakeUpdateService()))
        let waiting = FakeUpdateService(pendingInstall: PendingUpdate(version: "0.3.1", waitingFor: [.generating]))
        #expect(UpdateReadyNotice.shows(waiting))
        waiting.installLater()
        #expect(!UpdateReadyNotice.shows(waiting), "Later hides the notice")
        #expect(waiting.pendingInstall?.noticeDismissed == true, "the relaunch still waits for the answer")
        waiting.installNow()
        #expect(waiting.installs == 1 && waiting.pendingInstall == nil)
    }

    @Test func firstRunAsksOnlyACopyThatUpdatesItself() {
        #expect(OnboardingView.asksAboutUpdates(FakeUpdateService()))
        #expect(!OnboardingView.asksAboutUpdates(FakeUpdateService(status: .unavailable("Built from source."))))
        let updates = FakeUpdateService()
        updates.answerAutomaticChecks(true)
        #expect(updates.automaticallyChecks && updates.hasAnsweredAutomaticChecks)
    }

    @Test(arguments: [ColorScheme.light, .dark])
    func settingsPaneRenders(colorScheme: ColorScheme) throws {
        let updates = FakeUpdateService(status: .upToDate, automaticallyChecks: true,
                                        lastCheck: Date().addingTimeInterval(-3600),
                                        pendingInstall: PendingUpdate(version: "0.3.1", waitingFor: [.recording]))
        let view = SettingsView(settings: FixtureSettings(), updates: updates, pane: .updates)
        try Snapshot.render(view, name: "08-settings-updates", canvas: CGSize(width: 1280, height: 1520),
                            colorScheme: colorScheme)
        let unavailable = SettingsView(updates: FakeUpdateService(status: .unavailable("Built from source.")),
                                       pane: .updates)
        try Snapshot.render(unavailable, name: "08-settings-updates-unavailable", colorScheme: colorScheme)
    }

    @Test(arguments: [false, true])
    func firstRunCardRenders(answered: Bool) throws {
        let updates = FakeUpdateService()
        if answered { updates.answerAutomaticChecks(true) }
        let view = OnboardingView(library: FixtureModelLibrary(), updates: updates, step: .mail, onFinish: {})
        try Snapshot.render(view, name: "01-first-run-updates-\(answered ? "answered" : "asked")",
                            framing: .centered(width: 1040))
    }
}
