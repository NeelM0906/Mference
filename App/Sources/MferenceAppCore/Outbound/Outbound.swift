import Foundation

/// Parts of the open agent program that are built but not offered yet. Each
/// turns on for everyone once its wave has passed its errands.
public enum OpenAgentFeatures {
    /// Asks before private text from the chat leaves in a web search or page
    /// address (App/CONTRACTS.md, "What leaves the Mac").
    public static let asksBeforePrivateTextLeaves = false

    /// Chats find and read Apple Mail (`MailToolsPlugin`): `find_mail` and
    /// `read_mail`, nothing else. Goes on together with the check above, and
    /// does nothing without it (`ToolPlugin.needsPrivateTextCheck`).
    public static let mailTools = false

    /// The other tools of `MailToolsPlugin`: newsletters, unsubscribe,
    /// charges, leaks. Merging one never puts it into the app by itself.
    public static let mailErrands = false
}

/// One labelled piece of what a call sends out.
public struct OutboundField: Sendable, Hashable, Codable {
    public var label: String
    public var text: String

    public init(_ label: String, _ text: String) {
        self.label = label
        self.text = text
    }

    /// A page's address, read as a person would: "%20" and "+" can hide
    /// words, and one broken escape must not hide the rest. A "+" that starts
    /// a number (/call/+15550100142) belongs to it.
    public static func page(_ address: String) -> OutboundField {
        var bytes: [UInt8] = [], rest = Array(address.utf8)[...]
        while let byte = rest.popFirst() {
            let digits = String(decoding: rest.prefix(2), as: UTF8.self)
            if byte == UInt8(ascii: "%"), digits.count == 2, digits.allSatisfy(\.isHexDigit),
               let decoded = UInt8(digits, radix: 16) {
                bytes.append(decoded)
                rest = rest.dropFirst(2)
            } else {
                let startsNumber = rest.first.map { (0x30...0x39).contains($0) } == true
                    && bytes.last.map { $0 < 0x80 && !Character(UnicodeScalar($0)).isLetter && !Character(UnicodeScalar($0)).isNumber } != false
                bytes.append(byte == UInt8(ascii: "+") && !startsNumber ? UInt8(ascii: " ") : byte)
            }
        }
        return OutboundField("Page", String(decoding: bytes, as: UTF8.self))
    }
}

/// What a call would send, and where, in the exact words that would leave.
public struct OutboundContent: Sendable, Hashable, Codable {
    /// Who receives it, as the person would name it ("Web search", a site).
    public var destination: String
    public var fields: [OutboundField]

    /// The destination of a web search, which goes to no single site.
    static let webSearch = "Web search"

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
    /// Ask, whatever the chat allows, with these parts marked (none, when the
    /// doubt is about the whole). The row keeps nothing of the call.
    case review([OutboundMark])
    /// Never send it. The text is for the model.
    case refuse(String)
}

/// One call that left, for "What Mference sent". A row says what was sent
/// only when none of it was private. A call that carried private text, and
/// any call from a private chat, keeps the time, the tool and the person's
/// answer (owner, 2026-12-23: masking parts of a text always let some
/// through).
public struct OutboundRow: Sendable, Hashable, Codable {
    public enum Answer: String, Sendable, Hashable, Codable {
        case notAsked, approved
    }

    public var date: Date
    public var tool: String
    /// Where it went and what it sent; nil when that is not kept.
    public var content: OutboundContent?
    /// Why `content` is missing. False in a private chat, whose rows do not
    /// say even that.
    public var hadPrivateText: Bool
    public var answer: Answer

    init(_ request: OutboundRequest, hadPrivateText: Bool, isPrivateChat: Bool, answer: Answer, date: Date) {
        self.date = date
        tool = request.tool
        content = isPrivateChat || hadPrivateText ? nil : request.content
        self.hadPrivateText = !isPrivateChat && hadPrivateText
        self.answer = answer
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
