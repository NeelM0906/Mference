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
            let plain = claim.replacing("**", with: "").replacing(#/^#{1,6}\s+/#, with: "")
            if claimsAction(plain) {
                warnings.append(prefix + "No action was performed. Remove the success claim and keep drafts unsent.")
            }
            let fact = Fact(plain)
            var missing = fact.numbers
            var missingCodes = fact.codes
            var quotedValue = false
            if cited.isEmpty, missing.isEmpty, missingCodes.isEmpty, nonassertion(claim, plain: plain) { continue }
            // Without a citation check only whether literals appear anywhere.
            // This never resolves the missing attribution or verifies a claim.
            let candidates = cited.isEmpty && (!missing.isEmpty || !missingCodes.isEmpty)
                ? sources.indices.map { $0 + 1 } : cited
            for number in candidates {
                if index[number] == nil { index[number] = Excerpt(sources[number - 1].text) }
                guard let excerpt = index[number] else { continue }
                missing.subtract(excerpt.numbers)
                missingCodes.subtract(excerpt.codes)
                guard !cited.isEmpty else { continue }
                if let field = fact.field, let value = fact.value, excerpt.values[field]?.contains(value) == true {
                    quotedValue = true
                }
                if cited.count == 1, excerpt.rowMismatch(fact) {
                    warnings.append(prefix + "Check the row in [\(number)]. The figures and labels don’t match a single record.")
                } else if let warning = excerpt.disagreement(with: fact, source: number) {
                    warnings.append(prefix + warning)
                } else if excerpt.words.isDisjoint(with: fact.words),
                          excerpt.codes.isDisjoint(with: fact.codes),
                          excerpt.numbers.isDisjoint(with: fact.numbers) {
                    warnings.append(prefix + "Check citation [\(number)]. No matching terms, codes or numbers were found in that excerpt.")
                }
            }
            if cited.isEmpty {
                if fact.numbers.isEmpty, missingCodes.isEmpty, plain.lowercased().hasPrefix("subject:"),
                   nonassertion(claim, plain: plain) { continue }
                warnings.append(prefix + "Add a citation to the selected source that supports this statement or remove the claim.")
            } else if cited.count > 1 {
                // Bind a figure to its local citation before considering
                // evidence elsewhere in a comparison.
                var start = statement.startIndex
                for marker in statement.matches(of: #/\[([1-9][0-9]*)\]/#) {
                    let portion = statement[start..<marker.range.lowerBound]
                    start = marker.range.upperBound
                    guard let number = Int(marker.1), let excerpt = index[number] else { continue }
                    let fragment = Fact(String(portion))
                    if !fragment.numbers.isSubset(of: excerpt.numbers) || !fragment.codes.isSubset(of: excerpt.codes)
                        || excerpt.rowMismatch(fragment) {
                        warnings.append(prefix + "Possible citation conflict. Check the figures and identifiers immediately before [\(number)].")
                    }
                }
            }
            if !missingCodes.isEmpty {
                let codes = missingCodes.sorted().joined(separator: ", ")
                warnings.append(prefix + "Unsupported codes (\(codes)). Check the full identifiers against the selected text.")
            }
            let equation = checkEquation(plain)
            if let equation {
                // A result is derived, not quoted. Only this equation may
                // account for the result. Both operands still need support.
                if !equation.operands.contains(equation.result) { missing.remove(equation.result) }
                warnings.append(prefix + (equation.correct
                    ? "The calculation adds up. Check which rows and units belong in it."
                    : "The calculation doesn’t equal the stated result. Check the figures."))
            }
            if !missing.isEmpty {
                let values = missing.sorted().joined(separator: ", ")
                warnings.append(prefix + "Unsupported numbers (\(values)). Cite the matching values or show a verified calculation.")
            } else if equation == nil, !fact.numbers.isEmpty,
                      plain.contains(#/[0-9]\s*[+×÷=*]\s*[$€£¥0-9]|\s[-/]\s/#)
                        || (!quotedValue && plain.lowercased().contains(#/\b(?:sum|total|difference|delta|average|combined)\b/#)) {
                warnings.append(prefix + "Check the calculation against the source values. Matching numbers alone do not verify the result.")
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

    /// Only for uncited text without figures or identifiers. Invalid markers
    /// and claimed actions have already been reviewed independently.
    private static func nonassertion(_ claim: String, plain: String) -> Bool {
        let lower = plain.lowercased().replacing("’", with: "'")
        if lower.hasSuffix("?"),
           lower.contains(#/^(?:(?:can|could|would|should|may|will) (?:we|you|i)\b|(?:which|what|where|when|who|how)\b)/#) {
            return true
        }
        if lower.contains(#/^please (?:confirm|clarify|specify|provide|let me know)\b/#) { return true }
        if lower.contains(#/^(?:i (?:can't|cannot|couldn't) (?:tell|determine|find|confirm|verify)|i (?:don't|do not) see)\b/#)
            || lower.contains(#/^(?:the )?(?:selected |provided )?(?:sources?|excerpts?|attachments?|text|documents?) (?:do not|does not|don't|doesn't) (?:specify|provide|state|list|mention|include|say)\b/#)
            || lower.contains(#/\b(?:is not|isn't|was not|wasn't) (?:specified|provided|stated|listed|included|mentioned) in (?:the )?(?:selected |provided )?(?:sources?|excerpts?|attachments?|text|documents?)$/#) {
            return !lower.contains(#/[,;]|\b(?:and|but|however|although)\b/#)
        }
        let label = claim.contains(#/^#{1,6}\s/#) || (claim.hasPrefix("**") && claim.hasSuffix("**"))
            || lower.hasPrefix("subject:") || lower.hasSuffix(":")
        guard label, lower.split(whereSeparator: \.isWhitespace).count <= 6 else { return false }
        let title = lower.replacing(#/^subject:\s*/#, with: "").replacing(#/^proposed /#, with: "")
        return !title.contains(#/:.+|\b(?:is|are|was|were|has|have|had|will|can|must|due|paid|ready|available|[a-z]+ed)\b|\bopen$/#)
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
            if lower.hasSuffix("?"), before.contains(#/^(?:can|could|would) you (?:confirm|check|clarify) (?:whether|if) /#) {
                continue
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
        let codes: Set<String>
        let field: String?
        let value: String?

        init(_ text: String) {
            // Keep identifiers case-sensitive, including internal hyphens and
            // underscores. Neither their digits nor prefixes are evidence on their own.
            var identifiers = Set<String>()
            let prose = text.replacing(#/[a-zA-Z0-9]+(?:[-_][a-zA-Z0-9]+)*/#) { match in
                let token = match.output
                guard token.contains(where: \.isLetter), token.contains(where: \.isNumber) else {
                    return String(token)
                }
                identifiers.insert(String(token))
                return " "
            }
            codes = identifiers
            let numeric = #/[+−-]?[$€£¥]?(?:(?:[0-9]{1,3}(?:,[0-9]{3})+|[0-9]+)(?:\.[0-9]+)?|\.[0-9]+)%?/#
            func normalized(_ token: Substring) -> String {
                String(token).replacing(",", with: "").replacing("−", with: "-")
            }
            numbers = Set(prose.matches(of: numeric).map { normalized($0.output) })
            words = Set(prose.lowercased().split { !$0.isLetter }.map(String.init))
                .subtracting(["a", "an", "the", "is", "are", "was", "were", "in", "on", "to", "of", "and"])
            // Only compare explicit fields with the same subject. Free prose
            // and different subjects do not establish a single-valued field.
            let lower = text.lowercased().replacing(numeric) { normalized($0.output) }
            let pair = lower.wholeMatch(of: #/(.+?)(?:\s+(?:is|was|are|were|did|does|do)\s+|:\s*)(.+)/#)
            field = pair.map { String($0.1).trimmingCharacters(in: .whitespaces) }
            value = pair.map { String($0.2) }
        }
    }

    private struct Excerpt {
        var words = Set<String>()
        var numbers = Set<String>()
        var codes = Set<String>()
        var rows = [Fact]()
        var labels = Set<String>()
        var values = [String: Set<String>]()

        init(_ text: String) {
            let rows = tableRows(in: text)
            for row in rows.dropFirst() {
                let record = Fact(row.joined(separator: "\t"))
                self.rows.append(record)
                labels.formUnion(record.words)
            }
            let separated = rows.isEmpty ? text : rows.map { $0.joined(separator: "\t") }.joined(separator: "\n")
            for statement in statements(separated) {
                let fact = Fact(statement.replacing(#/\[[0-9]+\]/#, with: "")
                    .trimmingCharacters(in: .whitespaces))
                words.formUnion(fact.words)
                numbers.formUnion(fact.numbers)
                codes.formUnion(fact.codes)
                if let field = fact.field, let value = fact.value {
                    values[field, default: []].insert(value)
                }
            }
        }

        func rowMismatch(_ claim: Fact) -> Bool {
            guard !rows.isEmpty, !claim.numbers.isEmpty, claim.numbers.isSubset(of: numbers) else { return false }
            let names = labels.intersection(claim.words)
            let keys = codes.intersection(claim.codes)
            guard !names.isEmpty || !keys.isEmpty else { return false }
            return !rows.contains { row in
                keys.isSubset(of: row.codes) && names.isSubset(of: row.words) &&
                    claim.numbers.isSubset(of: row.numbers)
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
