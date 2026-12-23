import Foundation

/// Parts of the open agent program that are built but not offered yet. Each
/// turns on for everyone once its wave has passed its errands.
public enum OpenAgentFeatures {
    /// Asks before private text from the chat leaves in a web search or page
    /// address (App/CONTRACTS.md, "What leaves the Mac").
    public static let asksBeforePrivateTextLeaves = false
}

/// One labelled piece of what a call sends out.
public struct OutboundField: Sendable, Hashable, Codable {
    public var label: String
    public var text: String

    public init(_ label: String, _ text: String) {
        self.label = label
        self.text = text
    }
}

/// What a call would send, and where, in the exact words that would leave.
public struct OutboundContent: Sendable, Hashable, Codable {
    /// Who receives it, as the person would name it ("Web search", a site).
    public var destination: String
    public var fields: [OutboundField]

    public init(destination: String, fields: [OutboundField]) {
        self.destination = destination
        self.fields = fields
    }
}

public struct OutboundRequest: Sendable, Hashable {
    public var tool: String
    public var content: OutboundContent
    public var conversation: UUID?

    public init(tool: String, content: OutboundContent, conversation: UUID?) {
        self.tool = tool
        self.content = content
        self.conversation = conversation
    }
}

/// A part of the outgoing text the person should see before it leaves.
public struct OutboundMark: Sendable, Hashable, Codable {
    /// The part, exactly as it stands in one of the fields.
    public var text: String
    /// "from your files, notes or messages".
    public var reason: String

    public init(_ text: String, reason: String) {
        self.text = text
        self.reason = reason
    }
}

public enum OutboundVerdict: Sendable, Hashable {
    case clear
    /// Ask, whatever the chat allows, with these parts marked.
    case review([OutboundMark])
    /// Never send it. The text is for the model.
    case refuse(String)
}

/// One call that left, for "What Mference sent". Marked parts are already
/// hidden, and a private chat's row holds only the tool and the time.
public struct OutboundRow: Sendable, Hashable, Codable {
    public enum Answer: String, Sendable, Hashable, Codable {
        case notAsked, approved
    }

    public var date: Date
    public var tool: String
    /// Empty for a private chat: a site's name can say what it was about.
    public var destination: String
    public var fields: [OutboundField]
    public var answer: Answer

    public init(date: Date, tool: String, destination: String, fields: [OutboundField], answer: Answer) {
        self.date = date
        self.tool = tool
        self.destination = destination
        self.fields = fields
        self.answer = answer
    }

    static let hidden = "[hidden]"

    init(_ request: OutboundRequest, marks: [OutboundMark], isPrivateChat: Bool, answer: Answer, date: Date) {
        let parts = marks.map(\.text).sorted { $0.count > $1.count }
        func hiding(_ text: String) -> String {
            parts.reduce(text) { $0.replacingOccurrences(of: $1, with: Self.hidden) }
        }
        let content = request.content
        let site = Self.isNamed(content.destination, in: parts) ? Self.hidden : content.destination
        self.init(date: date, tool: request.tool, destination: isPrivateChat ? "" : site,
                  fields: isPrivateChat ? [] : content.fields.map { OutboundField($0.label, hiding($0.text)) },
                  answer: answer)
    }
}

extension OutboundRow {
    /// Whether a marked part names `destination` or shares a word with it: a
    /// mark can be one word of a site's name, or an address around it.
    private static func isNamed(_ destination: String, in parts: [String]) -> Bool {
        func words(_ text: String) -> Set<String> {
            Set(text.lowercased().split { !$0.isLetter && !$0.isNumber }.filter { $0.count >= 4 }.map(String.init))
        }
        let name = words(destination)
        return parts.contains { part in
            part.localizedCaseInsensitiveContains(destination) || !words(part).isDisjoint(with: name)
        }
    }
}

/// Looks at everything a tool call sends out, and keeps the record of it.
public protocol OutboundChecking: Sendable {
    func check(_ request: OutboundRequest, personWrote: [String]) async -> OutboundVerdict
    /// Called right before the call runs.
    func record(_ row: OutboundRow) async
}

/// Until the privacy layer is offered: nothing is marked, nothing is kept.
public struct UncheckedOutbound: OutboundChecking {
    public init() {}
    public func check(_ request: OutboundRequest, personWrote: [String]) async -> OutboundVerdict { .clear }
    public func record(_ row: OutboundRow) async {}
}

/// The chat's own text, read when an answer starts: what the person typed,
/// and what came from their files, mail, calendar, notes and memory.
public struct ChatText: Sendable, Hashable {
    public var personWrote: [String]
    public var privateText: [String]
    public var isPrivateChat: Bool

    public init(personWrote: [String] = [], privateText: [String] = [], isPrivateChat: Bool = false) {
        self.personWrote = personWrote
        self.privateText = privateText
        self.isPrivateChat = isPrivateChat
    }
}
