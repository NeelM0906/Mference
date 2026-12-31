import Foundation

/// Checks a tool's destination, labels and values before anything leaves.
/// Refuse recognized secrets even if the person typed them. Ask about
/// possible passwords and personal details the person didn't type.
public struct PrivacyCheck: OutboundChecking {
    public init() {}

    public func check(_ request: OutboundRequest, personWrote: [String]) async -> OutboundVerdict {
        let found = Self.details(in: request.content)
        if let secret = found.first(where: { $0.kind.neverLeaves }) {
            return .refuse("\(request.tool) was not run because it would send \(secret.kind.name). Passwords, card "
                + "numbers and keys never leave this Mac. Do not try to send it another way.")
        }
        guard !found.isEmpty else { return .clear }
        let typed = TypedDetails(personWrote)
        let marks = found.filter { !typed.contains($0) }.map { OutboundMark($0.text, reason: $0.kind.name) }
        return marks.isEmpty ? .clear : .review(marks)
    }

    /// Free keeps no history of outbound calls.
    public func record(_ row: OutboundRow) async {}

    private static func texts(of content: OutboundContent) -> [String] {
        [content.destination] + content.fields.flatMap { [$0.label, $0.text] }
    }

    struct Detail: Hashable {
        let kind: PersonalDetail.Kind
        let text: String
    }

    /// Each detail once, in the order of the fields. What a field is called
    /// counts: "password" with "correcthorse" in it is one. It stands on a line
    /// of its own, since a table starts a line.
    static func details(in content: OutboundContent) -> [Detail] {
        var seen: Set<Detail> = []
        let mention = Passwords.Mention(in: texts(of: content).flatMap { readings(of: $0) }.map { PlainText($0).text })
        return (details(in: content.destination, mention) + content.fields.flatMap { field -> [Detail] in
            if Passwords.isField(field.label, holding: field.text) { return [Detail(kind: .password, text: field.text)] }
            let found = details(in: "\(field.label):\n\(field.text)", mention)
            // In "Kennwort" or "Wi-Fi pass" also a few ordinary words are one.
            let isShort = 4...60 ~= field.text.count && !field.text.contains(where: \.isNewline)
            if found.isEmpty, isShort, !Passwords.isSwitch(field.text[...]), Passwords.isName(field.label) {
                return [Detail(kind: .possiblePassword, text: field.text)]
            }
            return found
        }).filter { seen.insert($0).inserted }
    }

    /// From the text as its receiver reads it. The other readings only add a
    /// kind that this one lacks: they cut details in the wrong place.
    private static func details(in text: String, _ mention: Passwords.Mention) -> [Detail] {
        var found: [Detail] = []
        for (index, reading) in readings(of: text).enumerated() {
            let kinds = Set(found.map(\.kind))
            found += PrivacyRules.find(in: reading, mention).filter { !kinds.contains($0.kind) }
                .map { Detail(kind: $0.kind, text: String(reading[$0.range])) }
                // "reset%20netflix%20password" looks like one only undecoded.
                .filter { index == 0 || $0.kind != .possiblePassword || !$0.text.contains { "%+\\".contains($0) } }
        }
        return found
    }

    /// The text once decoded, since "%20" of a web address and "\\n" of JSON
    /// hide where a detail starts; as it stands; and with a space for "+", as
    /// a web form writes it.
    static func readings(of text: String, formEncoded: Bool = true) -> [String] {
        let plain = unescaped(text), decoded = percentDecoded(plain)
        // Before "%2B" becomes a real "+".
        return [decoded] + (decoded == text ? [] : [text])
            + (formEncoded && plain.contains("+") ? [percentDecoded(plain.replacing("+", with: " "))] : [])
    }

    /// Each "%20" as its byte, also beside a stray "%" and where the bytes are
    /// no valid text.
    private static func percentDecoded(_ text: String) -> String {
        guard text.utf8.contains(UInt8(ascii: "%")) else { return text }
        func value(_ byte: UInt8) -> UInt8? { Character(Unicode.Scalar(byte)).hexDigitValue.map(UInt8.init) }
        let bytes = Array(text.utf8)
        var out: [UInt8] = []
        var index = 0
        while index < bytes.count {
            if bytes[index] == UInt8(ascii: "%"), index + 2 < bytes.count,
               let high = value(bytes[index + 1]), let low = value(bytes[index + 2]) {
                out.append(high << 4 | low)
                index += 3
            } else {
                out.append(bytes[index])
                index += 1
            }
        }
        return String(decoding: out, as: UTF8.self)
    }

    /// JSON's escapes: a space for the ones that are one, else the sign.
    private static func unescaped(_ text: String) -> String {
        guard text.utf8.contains(UInt8(ascii: "\\")) else { return text }
        var out = String.UnicodeScalarView()
        var rest = text.unicodeScalars[...]
        while let scalar = rest.popFirst() {
            guard scalar == "\\", let escaped = rest.popFirst() else {
                out.append(scalar)
                continue
            }
            if escaped == "u", rest.prefix(4).count == 4, let code = UInt32(String(rest.prefix(4)), radix: 16) {
                rest = rest.dropFirst(4)
                out.append(Unicode.Scalar(code) ?? " ")
            } else {
                out.append("nrtbf".unicodeScalars.contains(escaped) ? " " : escaped)
            }
        }
        return String(out)
    }
}
