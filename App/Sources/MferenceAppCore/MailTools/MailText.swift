import Foundation

/// Text from a mail as a tool result shows it. It is untrusted: someone else
/// wrote every part of it, the sender's name and the folder's included.
enum MailText {
    /// The markers file text has, so a result cut to fit later in the chat
    /// still closes them (`ToolResultBudget.openFence`).
    static func fenced(_ lines: [String]) -> String {
        (["<<<FILE CONTENT>>>"] + lines + ["<<<END FILE CONTENT>>>"]).joined(separator: "\n")
    }

    /// One field on one line: it cannot start another field, close the fence,
    /// call a tool or pass for one of the app's source numbers.
    static func line(_ text: String, limit: Int? = 200) -> String {
        FilesToolbox.neutralize(ToolPresentation.line(text, limit: limit))
    }

    /// A message's text, line by line, without the invisible characters
    /// newsletters pad their previews with.
    static func body(_ text: String) -> String {
        MailMessageParser.normalize(text.split(separator: "\n", omittingEmptySubsequences: false)
            .map { line(String($0), limit: nil) }.joined(separator: "\n"))
    }

    /// "Priya Raman (priya@example.com)": always with the address, as anyone
    /// can write any name.
    static func person(name: String, address: String) -> String {
        name.isEmpty || name == address ? line(address) : "\(line(name)) (\(line(address)))"
    }

    /// `text` in pieces of at most `limit` characters, cut at a line end when
    /// one is near.
    static func parts(_ text: String, limit: Int) -> [String] {
        var parts: [String] = []
        var rest = Substring(text)
        while rest.count > limit {
            let hard = rest.index(rest.startIndex, offsetBy: limit)
            let near = rest.index(hard, offsetBy: -limit / 8)
            let end = rest[near..<hard].lastIndex(of: "\n") ?? hard
            parts.append(String(rest[..<end]))
            rest = rest[end...].drop(while: \.isNewline)
        }
        return parts + (rest.isEmpty && !parts.isEmpty ? [] : [String(rest)])
    }
}
