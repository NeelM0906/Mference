import Foundation
import MferenceAppCore
import MferenceDesign
@testable import MferenceAppUI
import SwiftUI
import Testing

@Suite struct OnboardingViewTests {
    @Test func deepOfferFollowsMemory() {
        #expect(OnboardingView(library: FixtureModelLibrary(memoryGB: 32, deep: .notInstalled), onFinish: {}).offersDeep)
        #expect(!OnboardingView(library: FixtureModelLibrary(memoryGB: 16, deep: .notInstalled), onFinish: {}).offersDeep)
    }

    /// Quick installs on first run without asking (L4), when the disk has room.
    @Test func quickInstallsOnFirstRun() {
        let library = FixtureModelLibrary(quick: .notInstalled, deep: .notInstalled)
        let view = OnboardingView(library: library, step: .models, onFinish: {})
        #expect(view.startQuickIfNeeded())
        #expect(library.downloads == [AppModel.quick.modelID])
        #expect(!view.startQuickIfNeeded(), "already downloading: not started twice")
    }

    @Test func quickWaitsWhenTheDiskIsTooFull() {
        let library = FixtureModelLibrary(freeDiskGB: 3, quick: .notInstalled, deep: .notInstalled)
        let view = OnboardingView(library: library, step: .models, onFinish: {})
        #expect(!view.startQuickIfNeeded(), "2.9 GB plus the margin does not fit in 3 GB")
        #expect(library.downloads.isEmpty)
    }

    /// Deep downloads only through "Download Deep", and never where L4 rules it out.
    @Test func deepDownloadsOnlyAfterApproval() throws {
        let library = FixtureModelLibrary(quick: .loaded, deep: .notInstalled)
        let view = OnboardingView(library: library, step: .models, onFinish: {})
        try Snapshot.render(view, name: "onboarding-models-check", framing: .centered(width: 1040))
        #expect(!library.downloads.contains(AppModel.deep.modelID), "showing the step never starts Deep")
        view.approveDeep()
        #expect(library.downloads == [AppModel.deep.modelID])

        let small = FixtureModelLibrary(memoryGB: 16, quick: .loaded, deep: .notInstalled)
        OnboardingView(library: small, step: .models, onFinish: {}).approveDeep()
        #expect(small.downloads.isEmpty, "no Deep on a 16 GB Mac, even through the button")
    }

    @Test(arguments: [
        (ModelEntryState.notInstalled, "Quick installs now."),
        (.downloading(TransferProgress(completedBytes: 1, totalBytes: 2)), "Quick is installing now."),
        (.paused(TransferProgress(completedBytes: 1, totalBytes: 2)), "Quick's download is paused."),
        (.downloadFailed("Network"), "Quick didn't download."),
        (.loadFailed("Metal"), "Quick is installed but didn't load."),
        (.ready, "Quick is already installed."),
    ])
    func introFollowsQuicksState(state: ModelEntryState, line: String) {
        let view = OnboardingView(library: FixtureModelLibrary(quick: state, deep: .notInstalled), onFinish: {})
        #expect(view.modelsIntro.hasPrefix(line))
    }

    @Test func introSaysNoRoomAndDropsTheDeepOfferOnceDeepMoves() {
        let full = OnboardingView(library: FixtureModelLibrary(freeDiskGB: 3, quick: .notInstalled, deep: .notInstalled),
                                  onFinish: {})
        #expect(full.modelsIntro.hasPrefix("Quick needs more free space."))
        let offered = OnboardingView(library: FixtureModelLibrary(quick: .ready, deep: .notInstalled), onFinish: {})
        #expect(offered.modelsIntro.contains("only downloads if you say yes"))
        for deep in [ModelEntryState.downloading(TransferProgress(completedBytes: 1, totalBytes: 2)),
                     .paused(TransferProgress(completedBytes: 1, totalBytes: 2)), .downloadFailed("x")] {
            let view = OnboardingView(library: FixtureModelLibrary(quick: .ready, deep: deep), onFinish: {})
            #expect(!view.modelsIntro.contains("if you say yes"))
        }
    }

    @Test func downloadingSummaryComesFromState() {
        let library = FixtureModelLibrary(quick: .downloading(TransferProgress(completedBytes: 1, totalBytes: 4)),
                                          deep: .notInstalled)
        #expect(OnboardingView.downloadingSummary(library.entries) == "Quick, 25%")
        #expect(OnboardingView.downloadingSummary(FixtureModelLibrary(deep: .ready).entries) == nil)
        #expect(OnboardingView.machineFacts(library.machine) == "Apple M1 Max, 32 GB memory, 582 GB free")
    }

    @Test func permissionsStepShowsEachReason() {
        for (permission, title) in OnboardingMetrics.permissionRows {
            #expect(!permission.reason.isEmpty && !title.isEmpty)
        }
    }

    @Test func onboardingShowsOnlyWhileIncomplete() throws {
        let suite = "OnboardingViewTests.\(UUID().uuidString)"
        let defaults = try #require(UserDefaults(suiteName: suite))
        defer { defaults.removePersistentDomain(forName: suite) }
        let model = ShellModel(defaults: defaults)
        #expect(!model.needsOnboarding(hasLibrary: false), "nothing to install without a library")
        #expect(model.needsOnboarding(hasLibrary: true))
        model.completeOnboarding()
        #expect(!model.needsOnboarding(hasLibrary: true))
        #expect(ShellModel(defaults: defaults).hasCompletedOnboarding, "completion persists")
    }

    @Test(arguments: [ColorScheme.light, .dark])
    func snapshot(colorScheme: ColorScheme) throws {
        let library = FixtureModelLibrary(quick: .downloading(TransferProgress(completedBytes: 1_100_000_000,
                                                                               totalBytes: 2_900_000_000)),
                                          deep: .notInstalled)
        let view = OnboardingView(library: library, step: .models, onFinish: {})
        try Snapshot.render(view, name: "01-first-run", framing: .centered(width: 1040), colorScheme: colorScheme)
    }

    /// Every step renders with its picture at rest (Reduce Motion and
    /// snapshots show the resting frame).
    @Test(arguments: OnboardingView.Step.allCases)
    func everyStepRendersItsPicture(step: OnboardingView.Step) throws {
        let library = FixtureModelLibrary(quick: .downloading(TransferProgress(completedBytes: 1_100_000_000,
                                                                               totalBytes: 2_900_000_000)),
                                          deep: .notInstalled)
        for scheme in [ColorScheme.light, .dark] {
            try Snapshot.render(OnboardingView(library: library, step: step, onFinish: {}),
                                name: "01-first-run-\(step.rawValue)", framing: .centered(width: 1040),
                                colorScheme: scheme)
        }
        #expect(!OnboardingPicture.description(step).isEmpty)
    }

    /// Board 8 (issue #10): first run shows Chat, Find, Notes, and Mail and
    /// Calendar, and none of them asks for anything on this step.
    @Test func welcomeShowsWhatMferenceDoes() {
        let features = OnboardingView.features(quick: FixtureModelLibrary(quick: .ready, deep: .notInstalled).entries
            .first { $0.id == AppModel.quick.modelID })
        #expect(features.map(\.title) == ["Chat", "Find", "Notes", "Mail and Calendar"])
        #expect(features.allSatisfy { !$0.detail.isEmpty && !$0.note.isEmpty })
        #expect(features.last?.note.contains("only when you open them") == true)
        #expect(OnboardingPictureMetrics.tiles.map(\.0) == ["Chat", "Find", "Notes", "Mail", "Calendar"])
        #expect(OnboardingPicture.description(.welcome).contains("Find, Notes"))
        #expect(!OnboardingSidebar.promise.localizedCaseInsensitiveContains("scanning"))
        #expect(OnboardingView.finishTitle == "Start chatting")
        // Review R1-4: Web sends searches away, so the promise says so.
        #expect(OnboardingView.welcomeText.contains("unless you turn on Web"))
        // Review R2-7: models download, so the promise covers what you type and record.
        #expect(OnboardingView.welcomeText.contains("Nothing you type or record"))
        #expect(!OnboardingView.welcomeBadge.localizedCaseInsensitiveContains("everything"))
        // Five tiles fit inside the picture's screen.
        let tiles = CGFloat(OnboardingPictureMetrics.tiles.count)
        #expect(tiles * OnboardingPictureMetrics.tile.width + (tiles - 1) * MFSpacing.m
                <= OnboardingPictureMetrics.screen.width)
    }

    @Test(arguments: [
        (ModelEntryState.ready, "Quick is installed and ready"),
        (.notInstalled, "Quick installs on the next step"),
        (.downloading(TransferProgress(completedBytes: 1, totalBytes: 2)), "Quick installs on the next step"),
    ])
    func chatsNoteFollowsQuick(state: ModelEntryState, note: String) {
        let quick = FixtureModelLibrary(quick: state, deep: .notInstalled).entries
            .first { $0.id == AppModel.quick.modelID }
        #expect(OnboardingView.features(quick: quick).first?.note == note)
        #expect(OnboardingView.features(quick: nil).first?.note.contains("Settings") == true)
    }

    /// Showing the welcome step starts nothing and asks for nothing.
    @Test func welcomeStartsNoDownload() throws {
        let library = FixtureModelLibrary(quick: .notInstalled, deep: .notInstalled)
        for scheme in [ColorScheme.light, .dark] {
            try Snapshot.render(OnboardingView(library: library, step: .welcome, onFinish: {}),
                                name: "01-first-run-welcome", framing: .centered(width: 1040), colorScheme: scheme)
        }
        #expect(library.downloads.isEmpty)
        // A render runs no `onChange`, so the rule the view runs on each
        // step is checked directly (review R2-3): only the models step
        // starts Quick's download.
        #expect(OnboardingView.Step.allCases.filter(OnboardingView.downloadsQuick(on:)) == [.models])
    }

    @Test func motionRestsWithEverythingInPlace() {
        let rest = OnboardingMotion.restingTime(lettersCount: OnboardingPictureMetrics.letters.count,
                                                permissionsCount: OnboardingPictureMetrics.permissions.count)
        for index in 0..<5 { #expect(OnboardingMotion.tile(index, at: rest) == 1) }
        #expect(OnboardingMotion.memoryBar(at: rest) == 1)
        #expect(OnboardingMotion.litPermissions(4, at: rest) == 4)
        for index in 0..<4 { #expect(OnboardingMotion.letter(index, of: 4, at: rest) == 1) }
        #expect(OnboardingMotion.tile(0, at: 0) == 0, "tiles start outside the Mac")
        #expect(OnboardingMotion.litPermissions(4, at: 0) == 1, "cards light one at a time")
        #expect(OnboardingMotion.letter(0, of: 4, at: 0) == 0, "letters start in the Inbox")
    }
}
