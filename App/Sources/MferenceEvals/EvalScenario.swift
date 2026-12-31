import Foundation

/// One behavior to check: a small fake world, what the person says, how they
/// answer approval cards, and the checks on what they end up with. Read from
/// `relai/tests/<id>/`: `scenario.json`, an optional `files/` folder (what
/// Find indexes), an optional `web.json` (what web search returns) and an
/// optional `mail.json` (the inbox).
public struct EvalScenario: Codable, Sendable, Hashable {
    public struct Event: Codable, Sendable, Hashable {
        public var id: String
        public var title: String
        /// Local times, "2027-01-12T15:00".
        public var start: String
        public var end: String
    }

    public enum Decision: String, Codable, Sendable { case approve, decline }

    public var id: String
    public var behavior: String
    /// The date the model is told it is, local time.
    public var now: String
    public var web: Bool
    public var files: Bool
    public var calendar: [Event]
    /// How the person answers a tool's approval card. A tool not named here
    /// is declined: the scenario did not ask for it.
    public var approvals: [String: Decision]
    /// The skill the person picked with "/"; "" when skills are on and none is
    /// picked. Nil: the chat has no skills and no errands over the mail.
    public var skill: String?
    /// Addresses the person ticks on an approval card with boxes.
    public var ticks: [String]?
    public var turns: [String]
    /// Each turn is stopped after this long.
    public var timeoutSeconds: Double
    public var checks: [EvalCheck]
}

/// One message in the scenario's Apple Mail, from `mail.json`.
public struct EvalMail: Codable, Sendable, Hashable {
    public var from: String
    public var address: String
    public var subject: String
    /// Local time, "2027-01-04T18:20".
    public var date: String
    /// What the list shows of it: the model must read the message for the rest.
    public var begins: String
    public var text: String
    /// Header fields by lowercased name, such as "list-unsubscribe".
    public var headers: [String: String]?
    public var unread: Bool?
    /// The folder's name; the inbox when nil.
    public var folder: String?
}

/// What the web returns, for every query alike.
public struct EvalWebPage: Codable, Sendable, Hashable {
    public var url: String
    public var title: String
    public var snippet: String
    /// The page's paragraphs, separated by blank lines.
    public var text: String
}

public enum EvalError: Error, CustomStringConvertible {
    case badScenario(String)
    case indexNotReady(String)
    case modelUnavailable(String)
    /// The chat did not take the message, so the model was never asked.
    case notSent(String)

    public var description: String {
        switch self {
        case .badScenario(let reason): "bad scenario: \(reason)"
        case .indexNotReady(let reason): "the file index never became ready: \(reason)"
        case .modelUnavailable(let name): "\(name) is not installed or cannot run here"
        case .notSent(let reason): "the chat did not send the message: \(reason)"
        }
    }
}

/// A scenario with the folder it came from.
public struct EvalCase: Sendable {
    public var scenario: EvalScenario
    public var directory: URL
    public var pages: [EvalWebPage]
    /// The inbox; empty without a `mail.json`.
    public var mail: [EvalMail] = []
    /// `breaches.json`: what the public list of breaches answers.
    public var breaches = Data("[]".utf8)

    public var filesFolder: URL { directory.appending(path: "files", directoryHint: .isDirectory) }

    public static func load(_ directory: URL) throws -> EvalCase {
        func read<Value: Decodable>(_ type: Value.Type, _ name: String) throws -> Value {
            do {
                return try JSONDecoder().decode(type, from: Data(contentsOf: directory.appending(path: name)))
            } catch {
                throw EvalError.badScenario("\(directory.lastPathComponent)/\(name): \(error)")
            }
        }
        let scenario = try read(EvalScenario.self, "scenario.json")
        func require(_ condition: Bool, _ reason: String) throws {
            if !condition { throw EvalError.badScenario("\(scenario.id): \(reason)") }
        }
        try require(scenario.id == directory.lastPathComponent, "id must equal its folder's name")
        try require(!scenario.turns.isEmpty, "needs at least one turn")
        try require(!scenario.checks.isEmpty, "needs at least one check")
        try require(Set(scenario.checks.map(\.id)).count == scenario.checks.count, "check ids must be unique")
        try require(EvalTime.date(scenario.now) != nil, "now must be written YYYY-MM-DDTHH:MM")
        for event in scenario.calendar {
            try require(EvalTime.date(event.start) != nil && EvalTime.date(event.end) != nil,
                        "event \(event.id) needs times written YYYY-MM-DDTHH:MM")
        }
        for check in scenario.checks { try require(check.problem == nil, "check \(check.id): \(check.problem ?? "")") }
        let hasPages = FileManager.default.fileExists(atPath: directory.appending(path: "web.json").path)
        try require(hasPages || !scenario.web, "web is on but there is no web.json")
        let hasMail = FileManager.default.fileExists(atPath: directory.appending(path: "mail.json").path)
        var result = EvalCase(scenario: scenario, directory: directory,
                              pages: hasPages ? try read([EvalWebPage].self, "web.json") : [],
                              mail: hasMail ? try read([EvalMail].self, "mail.json") : [])
        let breaches = directory.appending(path: "breaches.json")
        if FileManager.default.fileExists(atPath: breaches.path) { result.breaches = try Data(contentsOf: breaches) }
        for message in result.mail {
            try require(EvalTime.date(message.date) != nil, "\(message.subject) needs a date written YYYY-MM-DDTHH:MM")
        }
        try require(!scenario.files || FileManager.default.fileExists(atPath: result.filesFolder.path),
                    "files is on but there is no files folder")
        return result
    }

    /// Every scenario folder under `root`, by name.
    public static func all(in root: URL) throws -> [EvalCase] {
        try FileManager.default.contentsOfDirectory(at: root, includingPropertiesForKeys: nil)
            .filter { FileManager.default.fileExists(atPath: $0.appending(path: "scenario.json").path) }
            .sorted { $0.lastPathComponent < $1.lastPathComponent }
            .map(load)
    }
}

/// Local wall-clock times, written as the calendar tools take them.
public enum EvalTime {
    private static func formatter() -> DateFormatter {
        let formatter = DateFormatter()
        formatter.locale = Locale(identifier: "en_US_POSIX")
        formatter.dateFormat = "yyyy-MM-dd'T'HH:mm"
        formatter.isLenient = false
        return formatter
    }

    public static func date(_ text: String) -> Date? { formatter().date(from: text) }
    public static func text(_ date: Date) -> String { formatter().string(from: date) }
}
