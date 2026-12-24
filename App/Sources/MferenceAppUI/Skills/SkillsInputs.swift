import Foundation
import Observation

// What the Skills screen shows, apart from where it comes from: the app
// fills it from `SkillLibrary` (`LiveSkillsPage`), previews from
// `PreviewSkillsPage`.

/// One skill in the list.
public struct SkillRow: Sendable, Hashable, Identifiable {
    public enum Status: Sendable, Hashable {
        case on, off
        /// Off until the person has looked at it, again or for the first time.
        case review
        /// It cannot be used.
        case broken
    }

    public var id: String
    public var title: String
    public var detail: String
    public var systemImage: String
    public var isBuiltIn: Bool
    public var status: Status

    public init(id: String, title: String, detail: String, systemImage: String, isBuiltIn: Bool, status: Status) {
        self.id = id
        self.title = title
        self.detail = detail
        self.systemImage = systemImage
        self.isBuiltIn = isBuiltIn
        self.status = status
    }
}

/// Everything about one skill the person decides on.
public struct SkillCard: Sendable, Hashable {
    public struct Tool: Sendable, Hashable, Identifiable {
        public var title: String
        /// It changes or sends something, so Ask first asks before it runs.
        public var asks: Bool
        public var id: String { title }

        public init(_ title: String, asks: Bool = false) {
            self.title = title
            self.asks = asks
        }
    }

    public var title: String
    /// What it does and its licence.
    public var summary: String
    /// Why it is off, or that nobody checked it.
    public var notice: String?
    /// The author's words.
    public var does: [String]
    public var never: [String]
    public var tools: [Tool]
    /// What holds for its tools, scripts and unknown names.
    public var toolNote: String
    public var instructions: String
    /// The files the model can read beside them.
    public var files: [String]
    /// Why it cannot be turned on. Not empty: there is no Turn on.
    public var problems: [String]
    public var isOn: Bool
    public var isBuiltIn: Bool

    public init(title: String, summary: String, notice: String? = nil, does: [String] = [], never: [String] = [],
                tools: [Tool] = [], toolNote: String = "", instructions: String = "", files: [String] = [],
                problems: [String] = [],
                isOn: Bool = false, isBuiltIn: Bool = false) {
        self.title = title
        self.summary = summary
        self.notice = notice
        self.does = does
        self.never = never
        self.tools = tools
        self.toolNote = toolNote
        self.instructions = instructions
        self.files = files
        self.problems = problems
        self.isOn = isOn
        self.isBuiltIn = isBuiltIn
    }
}

/// A folder that could not be added, and why.
public struct SkillAddFailure: Sendable, Hashable {
    public var folder: String
    public var reasons: [String]

    public init(folder: String, reasons: [String]) {
        self.folder = folder
        self.reasons = reasons
    }
}

/// The Skills screen's state.
public protocol SkillsPage: AnyObject, Observable {
    var rows: [SkillRow] { get }
    func card(for id: SkillRow.ID) -> SkillCard?
    /// Looks at the folders again: files may have changed since.
    func refresh() async
    /// Returns the added skill's row, off until the person turns it on.
    func add(_ folder: URL) async -> Result<SkillRow.ID, SkillAddError>
    func setOn(_ on: Bool, for id: SkillRow.ID)
    func showFolder(of id: SkillRow.ID)
    /// Moves the folder to the Trash. False when that failed.
    func remove(_ id: SkillRow.ID) async -> Bool
}

public struct SkillAddError: Error, Hashable, Sendable {
    public var reasons: [String]
    public init(_ reasons: [String]) { self.reasons = reasons }
}
