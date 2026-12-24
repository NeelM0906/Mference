import Foundation

/// What `find_mail` looks for, and the search itself: a plain comparison
/// over what Mail's index holds (people, subject, the first lines).
struct MailSearch: Sendable, Hashable {
    /// Words to look for, folded; empty matches every message.
    var words: [String]
    var from: Date?
    /// The start of the day after the last one.
    var until: Date?
    var unreadOnly = false

    init(query: String, from: Date? = nil, until: Date? = nil, unreadOnly: Bool = false) {
        var seen: Set<String> = []
        words = Self.fold(query).split { !$0.isLetter && !$0.isNumber && !"@._+-".contains($0) }
            .map { $0.trimmingCharacters(in: CharacterSet(charactersIn: "@._+-")) }
            .filter { !$0.isEmpty && seen.insert($0).inserted }
        self.from = from
        self.until = until
        self.unreadOnly = unreadOnly
    }

    struct Result {
        /// In the order given (newest first).
        var messages: [MailMessageSummary]
        /// False: no message has every word, and these have the most of them.
        var hasEveryWord: Bool
    }

    func run(over messages: [MailMessageSummary]) -> Result {
        let inRange = messages.filter { message in
            (from.map { message.date >= $0 } ?? true) && (until.map { message.date < $0 } ?? true)
                && !(unreadOnly && message.isRead)
        }
        guard !words.isEmpty else { return Result(messages: inRange, hasEveryWord: true) }
        let counts = inRange.map { message in
            let text = Self.text(of: message)
            return words.count { text.contains($0) }
        }
        let most = counts.max() ?? 0
        guard most > 0 else { return Result(messages: [], hasEveryWord: true) }
        return Result(messages: zip(inRange, counts).filter { $0.1 == most }.map(\.0),
                      hasEveryWord: most == words.count)
    }

    private static func text(of message: MailMessageSummary) -> String {
        fold(([message.senderName, message.senderAddress, message.subject, message.snippet]
            + message.recipients.flatMap { [$0.name, $0.address] }).joined(separator: "\n"))
    }

    private static func fold(_ text: String) -> String {
        text.folding(options: [.caseInsensitive, .diacriticInsensitive, .widthInsensitive], locale: nil)
    }
}
