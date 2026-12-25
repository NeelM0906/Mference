import MferenceAppCore
import Observation
import SwiftUI

/// The shell's state: which section is showing, the search panel, and the
/// appearance choice. The app creates one and shares it with the menu
/// commands, so keyboard shortcuts and the pill bar drive the same state.
@Observable
public final class ShellModel {
    /// Automatic follows local time. Explicit choices persist independently of the clock.
    public enum Appearance: String, CaseIterable, Sendable {
        case automatic, light, dark, system

        public var colorScheme: ColorScheme? { colorScheme(at: .now) }

        func colorScheme(at date: Date, calendar: Calendar = .autoupdatingCurrent) -> ColorScheme? {
            switch self {
            case .automatic: (6..<17).contains(calendar.component(.hour, from: date)) ? .light : .dark
            case .system: nil
            case .light: .light
            case .dark: .dark
            }
        }

        public var next: Appearance {
            switch self {
            case .automatic: .light
            case .system: .automatic
            case .light: .dark
            case .dark: .system
            }
        }

        public var title: String {
            switch self {
            case .automatic: "Automatic"
            case .system: "Match the system"
            case .light: "Light"
            case .dark: "Dark"
            }
        }

        public var systemImage: String {
            switch self {
            case .automatic: "clock"
            case .system: "circle.lefthalf.filled"
            case .light: "sun.max"
            case .dark: "moon"
            }
        }
    }

    public var selection: AppSection
    public var isSearchPresented = false
    public private(set) var appearance: Appearance
    /// First run finished (or skipped because no model library is wired yet).
    public private(set) var hasCompletedOnboarding: Bool

    @ObservationIgnored private let defaults: UserDefaults?
    static let appearanceKey = "shell.appearance"
    static let onboardingKey = "shell.onboardingCompleted"

    /// - Parameter defaults: where the appearance choice persists; nil keeps it in memory (tests).
    public init(selection: AppSection = .chat, defaults: UserDefaults? = .standard) {
        self.selection = Self.shown(selection)
        self.defaults = defaults
        appearance = defaults?.string(forKey: Self.appearanceKey).flatMap(Appearance.init(rawValue:)) ?? .automatic
        hasCompletedOnboarding = defaults?.bool(forKey: Self.onboardingKey) ?? false
    }

    /// First run shows until it is completed, and only once a model library
    /// is wired (it has nothing to install without one).
    public func needsOnboarding(hasLibrary: Bool) -> Bool {
        hasLibrary && !hasCompletedOnboarding
    }

    /// Marks first run as done and remembers it.
    public func completeOnboarding() {
        hasCompletedOnboarding = true
        defaults?.set(true, forKey: Self.onboardingKey)
    }

    /// Sets and remembers the appearance.
    public func setAppearance(_ appearance: Appearance) {
        self.appearance = appearance
        defaults?.set(appearance.rawValue, forKey: Self.appearanceKey)
    }

    /// The selected Settings pane and library state. The gear opens Models.
    public private(set) var settingsPane: SettingsView.Pane = .models
    public private(set) var settingsShowsLibrary = false
    private(set) var settingsRoute = 0

    /// Opens Settings at a section (chat's Memory "Review") or on the model
    /// library (the picker's "Manage models").
    public func openSettings(_ pane: SettingsView.Pane, showingLibrary: Bool = false) {
        settingsRoute += 1
        selectSettingsPane(pane, showingLibrary: showingLibrary)
        show(.settings)
    }

    /// Mirror local navigation in the workspace rail without recreating the Settings view.
    func selectSettingsPane(_ pane: SettingsView.Pane, showingLibrary: Bool) {
        settingsPane = pane
        settingsShowsLibrary = showingLibrary
    }

    /// The section to return to when Settings closes.
    public private(set) var sectionBeforeSettings: AppSection = .chat

    /// Work that must finish before a section is left, or nil when nothing
    /// waits. Notes sets it so dictation lands its last phrase before the
    /// editor goes away (spec 4.2); the switch happens when it returns.
    @ObservationIgnored public var finishBeforeLeaving: (@MainActor (AppSection) -> (@MainActor () async -> Void)?)?
    @ObservationIgnored private var pendingLeave: Task<Void, Never>?

    /// The longest a section switch waits for that work; past it the switch
    /// happens anyway (the editor keeps a phrase it was holding).
    @ObservationIgnored public var leaveTimeout: Duration = .seconds(3)

    public func show(_ section: AppSection) {
        // A switch already waiting: the newest choice wins (Chat, then back
        // to Notes, stays in Notes).
        if let pending = pendingLeave {
            pending.cancel()
            pendingLeave = nil
            if section == selection { return }
        }
        if section != selection, let finish = finishBeforeLeaving?(selection) {
            let limit = leaveTimeout
            pendingLeave = Task { [weak self] in
                await Self.waitAtMost(limit, for: finish)
                guard !Task.isCancelled else { return }
                self?.pendingLeave = nil
                self?.switchTo(section)
            }
            return
        }
        switchTo(section)
    }

    /// Runs `work`, but returns after `limit` even if it hasn't finished.
    static func waitAtMost(_ limit: Duration, for work: @escaping @MainActor () async -> Void) async {
        await withTaskGroup(of: Void.self) { group in
            group.addTask { await work() }
            group.addTask { try? await Task.sleep(for: limit) }
            await group.next()
            group.cancelAll()
        }
    }

    /// Waits for a section switch that is finishing work first (tests).
    func waitForPendingSwitch() async { await pendingLeave?.value }

    private func switchTo(_ section: AppSection) {
        let section = Self.shown(section)
        if section == .settings, selection != .settings {
            sectionBeforeSettings = selection
        }
        selection = section
        isSearchPresented = false
    }

    /// The Settings gear: opens Settings, or closes it back to the section
    /// that was showing before.
    public func toggleSettings() {
        if selection != .settings {
            settingsPane = .models
            settingsShowsLibrary = false
        }
        show(selection == .settings ? sectionBeforeSettings : .settings)
    }

    /// Keep the original shortcuts stable as the workspace grows: a new section goes last.
    public static let sections = AppSection.offered([.chat, .find, .mail, .calendar, .notes, .scan, .meetings, .errands,
                                                     .skills])

    /// A section the shell does not offer opens Chat instead.
    static func shown(_ section: AppSection, skills: Bool = OpenAgentFeatures.skills) -> AppSection {
        section.isComingLater || AppSection.offered([section], skills: skills).isEmpty ? .chat : section
    }

    /// The keyboard shortcut for a section: ⌘1-⌘9 for the pills, ⌘, for Settings.
    public static func shortcut(for section: AppSection) -> KeyEquivalent {
        if let index = sections.firstIndex(of: section) {
            return KeyEquivalent(Character(String(index + 1)))
        }
        return ","
    }
}
