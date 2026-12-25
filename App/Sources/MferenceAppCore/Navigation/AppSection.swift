import Foundation

// SHARED CONTRACT: the top pill bar (spec section 6, mockup chrome). U1 owns
// the shell that renders it; each team owns its section's screen.

/// A top-level screen in the pill bar, in mockup order, plus Settings.
/// Find (content search) sits after Chat (design canvas, locked 2026-11-19).
public enum AppSection: String, Sendable, Hashable, Codable, CaseIterable, Identifiable {
    case chat, find, mail, calendar, notes, errands, scan, settings, meetings, skills

    public var id: String { rawValue }

    /// The sections shown as pills (Settings is the gear at the right).
    public static let pills: [AppSection] = offered([.chat, .find, .mail, .calendar, .notes, .errands, .scan, .meetings, .skills])

    /// The sections of `list` this build offers: every list of sections goes
    /// through here, and Skills waits for `OpenAgentFeatures.skills`.
    public static func offered(_ list: [AppSection], skills: Bool = OpenAgentFeatures.skills) -> [AppSection] {
        list.filter { $0 != .skills || skills }
    }

    public var title: String {
        switch self {
        case .chat: "Chat"
        case .find: "Find"
        case .mail: "Mail"
        case .calendar: "Calendar"
        case .notes: "Notes"
        case .meetings: "Meetings"
        case .errands: "Errands"
        case .scan: "Scan"
        case .settings: "Settings"
        case .skills: "Skills"
        }
    }

    /// SF Symbol for the pill.
    public var systemImage: String {
        switch self {
        case .chat: "bubble.left"
        case .find: "doc.text.magnifyingglass"
        case .mail: "envelope"
        case .calendar: "calendar"
        case .notes: "note.text"
        case .meetings: "waveform"
        case .errands: "checklist"
        case .scan: "viewfinder"
        case .settings: "gearshape"
        case .skills: "wand.and.stars"
        }
    }

    public var isComingLater: Bool { false }
}
