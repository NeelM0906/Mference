import Foundation

/// The details the person typed in the chat, however they wrote them:
/// "070-174 06 05" is also "+46 70 174 06 05".
struct TypedDetails {
    private var exact: Set<PrivacyCheck.Detail> = []
    private var numbers: Set<String> = []

    init(_ texts: [String]) {
        // A literal "+" belongs to a typed address. Someone who typed
        // anna+news@post.example didn't type news@post.example.
        for text in texts.flatMap({ PrivacyCheck.readings(of: $0, formEncoded: false) }) {
            for detail in PrivacyRules.find(in: text) {
                let written = String(text[detail.range])
                let value = Self.normalized(.init(kind: detail.kind, text: written))
                exact.insert(value)
                if detail.kind == .phone { numbers.insert(value.text) }
            }
            // Numbers in a shape no rule knows, including an unlabelled SSN.
            var run = ""
            for group in DigitGroups(PlainText(text).text).groups {
                if group.join == nil {
                    if run.count >= 7 { numbers.insert(run) }
                    run = ""
                }
                run += group.digits.map(String.init).joined()
            }
            if run.count >= 7 { numbers.insert(run) }
        }
    }

    /// What may be a password is asked about, whoever typed it.
    func contains(_ detail: PrivacyCheck.Detail) -> Bool {
        if detail.kind == .possiblePassword { return false }
        let value = Self.normalized(detail)
        if exact.contains(value) { return true }
        if detail.kind == .socialSecurityNumber { return numbers.contains(value.text) }
        guard detail.kind == .phone else { return false }
        let phone = value.text.drop { $0 == "0" }
        return numbers.contains { digits in
            let typed = digits.drop { $0 == "0" }
            guard min(typed.count, phone.count) >= 7, abs(typed.count - phone.count) <= 3 else { return false }
            return typed.hasSuffix(phone) || phone.hasSuffix(typed)
        }
    }

    private static func normalized(_ detail: PrivacyCheck.Detail) -> PrivacyCheck.Detail {
        let value: String
        switch detail.kind {
        case .phone, .socialSecurityNumber:
            value = PlainText(detail.text).text.replacing("(0)", with: "").compactMap(DigitGroups.digit).map(String.init).joined()
        case .iban:
            value = detail.text.lowercased().filter { !$0.isWhitespace && $0 != "-" }
        default:
            // Removing hyphens or accents can turn one email address into another.
            value = detail.text.lowercased()
        }
        return .init(kind: detail.kind, text: value)
    }
}
