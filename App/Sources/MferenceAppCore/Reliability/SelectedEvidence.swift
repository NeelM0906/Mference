import Foundation

/// Advisory checks for an answer about an ordered selection of snapshots.
/// No tool receipts exist on this path. Only snapshot text supplies evidence.
public enum SelectedEvidence {
    public static func review(_ answer: String, sources: [SelectedSource]) -> [String] {
        var warnings = [String]()
        var index = [Int: Excerpt]()
        for (offset, statement) in statements(answer).enumerated() {
            let prefix = "Statement \(offset + 1). "
            var cited = [Int]()
            var invalid = false
            let claim = statement.replacing(#/\[[^\[\]]*\](?:\([^)]*\))?/#) { match in
                if let marker = match.output.wholeMatch(of: #/\[([1-9][0-9]*)\]/#),
                   let number = Int(marker.1), number <= sources.count {
                    if !cited.contains(number) { cited.append(number) }
                } else {
                    invalid = true
                }
                return " "
            }.trimmingCharacters(in: .whitespaces)
            if invalid || claim.contains("[") || claim.contains("]") {
                warnings.append(prefix + "Invalid citation. Use a separate [n] for each selected source.")
            }
            guard claim.contains(where: { $0.isLetter || $0.isNumber }) else { continue }
            if claimsAction(claim) {
                warnings.append(prefix + "No action was performed. Remove the success claim and keep drafts unsent.")
            }
            let fact = Fact(claim)
            if cited.isEmpty, fact.numbers.isEmpty, claim.hasSuffix("?"),
               claim.lowercased().contains(#/^(?:can|could|would|should|may|will) (?:we|you|i)\b/#) {
                continue
            }
            var supported = Set<String>()
            if cited.isEmpty {
                warnings.append(prefix + "Add a citation to the selected source that supports this statement or remove the claim.")
            }
            for number in cited {
                if index[number] == nil { index[number] = Excerpt(sources[number - 1].text) }
                guard let excerpt = index[number] else { continue }
                supported.formUnion(fact.numbers.intersection(excerpt.numbers))
                if let warning = excerpt.disagreement(with: fact, source: number) {
                    warnings.append(prefix + warning)
                } else if excerpt.words.isDisjoint(with: fact.words),
                          excerpt.numbers.isDisjoint(with: fact.numbers) {
                    warnings.append(prefix + "Check citation [\(number)]. No matching terms or numbers were found in that excerpt.")
                }
            }
            let missing = fact.numbers.subtracting(supported).sorted()
            if !missing.isEmpty {
                let values = missing.joined(separator: ", ")
                warnings.append(prefix + "Unsupported numbers (\(values)). Cite the matching values or show a verified calculation.")
            }
        }
        return warnings
    }

    private static func statements(_ text: String) -> [String] {
        text.split(whereSeparator: \.isNewline).flatMap { line -> [String] in
            // Attach trailing references before stripping list labels so
            // that a numeric answer followed by a period remains a claim.
            let content = String(line)
                .replacing(#/([.!?])\s+((?:\[[0-9]+\](?!\()\s*)+)/#) { " \($0.2)\($0.1) " }
                .replacing(#/^\s*(?:[0-9]+[.)]|[-*•])\s+/#, with: "")
                .replacing(#/[.!?]+(?=\s|$)|;/#) { $0.output.contains("?") ? "?\n" : "\n" }
            return content.split(whereSeparator: \.isNewline)
                .map { $0.trimmingCharacters(in: .whitespaces) }.filter { !$0.isEmpty }
        }
    }

    /// Match first-person completions, passive confirmations and terse
    /// success messages. A report like "Alex sent the email" is distinct.
    private static func claimsAction(_ text: String) -> Bool {
        let lower = text.lowercased().replacing("’", with: "'")
        let verb = #/\b(?:sent|emailed|forwarded|replied|scheduled|booked|created|updated|added|saved|deleted|removed|cancelled|canceled|posted|shared|submitted|moved|changed|completed)\b/#
        let firstPerson = #/\b(?:i|we)(?:'ve| have| had)? (?:just |already |successfully |went ahead and |gone ahead and )*$/#
        for match in lower.matches(of: verb) {
            let before = lower[..<match.range.lowerBound]
            if let subject = before.firstMatch(of: firstPerson) {
                let lead = before[..<subject.range.lowerBound]
                if lead.contains(#/\b(?:if|whether|suppose|imagine|wish|unless) $/#) { continue }
                return true
            }
            if before.isEmpty || before == "successfully "
                || before.contains(#/\b(?:was|were|is|are|has been|have been) (?:successfully )?$/#)
                || before.contains(#/^(?:the |your )?(?:e-?mail|message|invite|invitation|reply|event|meeting|file|note|reminder|draft) $/#) {
                return true
            }
        }
        return false
    }

    private struct Fact {
        let words: Set<String>
        let numbers: Set<String>
        let field: String?
        let value: String?

        init(_ text: String) {
            let numeric = #/[+−-]?[$€£¥]?(?:(?:[0-9]{1,3}(?:,[0-9]{3})+|[0-9]+)(?:\.[0-9]+)?|\.[0-9]+)%?/#
            var tokens = Set<String>()
            let lower = text.lowercased().replacing(numeric) { match in
                let token = String(match.output).replacing(",", with: "").replacing("−", with: "-")
                tokens.insert(token)
                return token
            }
            numbers = tokens
            words = Set(lower.split { !$0.isLetter }.map(String.init))
                .subtracting(["a", "an", "the", "is", "are", "was", "were", "in", "on", "to", "of", "and"])
            // Only compare explicit fields with the same subject. Free prose
            // and different subjects do not establish a single-valued field.
            let pair = lower.wholeMatch(of: #/(.+?)(?:\s+(?:is|was|are|were|did|does|do)\s+|:\s*)(.+)/#)
            field = pair.map { String($0.1).trimmingCharacters(in: .whitespaces) }
            value = pair.map { String($0.2) }
        }
    }

    private struct Excerpt {
        var words = Set<String>()
        var numbers = Set<String>()
        var values = [String: Set<String>]()

        init(_ text: String) {
            for statement in statements(separatingTableCells(in: text)) {
                let fact = Fact(statement.replacing(#/\[[0-9]+\]/#, with: "")
                    .trimmingCharacters(in: .whitespaces))
                words.formUnion(fact.words)
                numbers.formUnion(fact.numbers)
                if let field = fact.field, let value = fact.value {
                    values[field, default: []].insert(value)
                }
            }
        }

        func disagreement(with fact: Fact, source: Int) -> String? {
            guard let field = fact.field, let value = fact.value, let entries = values[field] else { return nil }
            for entry in entries where entry.hasPrefix(value + " ") {
                let suffix = entry.dropFirst(value.count)
                if suffix.contains(#/\b(?:if|unless|provided|providing|subject to|conditional on|contingent on|when|after)\b/#) {
                    return "Check [\(source)] and include the missing condition."
                }
            }
            guard entries.contains(where: { $0 != value && !$0.hasPrefix(value + " ") }) else { return nil }
            return "The claim appears to conflict with [\(source)]. Check the value or report the disagreement."
        }
    }
}
