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
        // Last, as leaving out an invisible character can bring two signs together.
        ToolEvidenceText.external(plain(ToolPresentation.line(text, limit: limit)))
    }

    /// `text` with its bracketed numbers rewritten, as the app would read them
    /// as its own source numbers, and without more accents than any writing
    /// uses. Scalar by scalar, so it does not depend on what counts as one
    /// character.
    private static func plain(_ text: String) -> String {
        let scalars = Array(text.unicodeScalars)
        var result = String.UnicodeScalarView()
        var marks = 0
        /// "[12]" starts at `index`: where it ends.
        func numberEnd(_ index: Int) -> Int? {
            let end = scalars[(index + 1)...].firstIndex { $0.properties.generalCategory != .decimalNumber } ?? index
            return end > index + 1 && scalars[end] == "]" ? end : nil
        }
        var closing: Int?
        for (index, scalar) in scalars.enumerated() {
            switch scalar.properties.generalCategory {
            case .nonspacingMark, .enclosingMark, .spacingMark:
                marks += 1
                if marks <= maximumMarks { result.append(scalar) }
                continue
            default: marks = 0
            }
            switch scalar {
            case "[":
                closing = numberEnd(index)
                result.append(closing == nil ? "[" : "［")
            case "]" where index == closing: result.append("］")
            default: result.append(scalar)
            }
        }
        return String(result)
    }

    /// Hebrew with vowels and accents, and Thai, need up to three.
    private static let maximumMarks = 4

    /// A message's text, line by line, without the invisible characters
    /// newsletters pad their previews with.
    static func body(_ text: String) -> String {
        MailMessageParser.normalize(text.split(separator: "\n", omittingEmptySubsequences: false)
            .map { line(String($0), limit: nil) }.joined(separator: "\n"))
    }

    /// "priya@example.com (Priya Raman)": the address first, as anyone can
    /// write any name, somebody else's address included.
    static func person(name: String, address: String) -> String {
        name.isEmpty || name == address ? line(address) : "\(line(address)) (\(line(name)))"
    }

    /// "1 email", "3 emails".
    static func count(_ number: Int, _ noun: String) -> String {
        "\(number.formatted(.number.locale(Locale(identifier: "en_US")))) \(noun)\(number == 1 ? "" : "s")"
    }

    /// "14 September 2026".
    static func day(_ date: Date) -> String {
        AppleChangeTools.spoken(date, time: false).split(separator: " ").dropFirst().joined(separator: " ")
    }

    /// `items` in pages of at most `count` entries and `limit` characters,
    /// each entry whole: a longer result is cut in the middle of the chat's
    /// request, where an entry could lose its id.
    static func pages<Item>(_ items: some Sequence<Item>, count: Int, limit: Int,
                            text: (Item) -> String) -> [[(item: Item, text: String)]] {
        var pages: [[(item: Item, text: String)]] = []
        var size = 0
        for item in items {
            let text = text(item), length = text.count + 2
            if pages.isEmpty || pages[pages.count - 1].count == count || size + length > limit {
                pages.append([])
                size = 0
            }
            pages[pages.count - 1].append((item, text))
            size += length
        }
        return pages
    }

    /// `text` in pieces of at most `limit` Unicode scalars (one character can
    /// hold any number of them), cut at a line end when one is near.
    static func parts(_ text: String, limit: Int) -> [String] {
        var parts: [String] = []
        var rest = text.unicodeScalars[...]
        while let hard = rest.index(rest.startIndex, offsetBy: limit, limitedBy: rest.endIndex), hard < rest.endIndex {
            let near = rest.index(hard, offsetBy: -limit / 8)
            let end = rest[near..<hard].lastIndex(of: "\n") ?? hard
            parts.append(String(rest[..<end]))
            rest = rest[end...].drop { $0 == "\n" }
        }
        return parts + (rest.isEmpty && !parts.isEmpty ? [] : [String(rest)])
    }
}
