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
            var portions = [(number: Int, text: Substring)]()
            var start = statement.startIndex
            var invalid = false
            let claim = statement.replacing(#/\[[^\[\]]*\](?:\([^)]*\))?/#) { match in
                if let marker = match.output.wholeMatch(of: #/\[([1-9][0-9]*)\]/#),
                   let number = Int(marker.1), number <= sources.count {
                    if !cited.contains(number) { cited.append(number) }
                    portions.append((number, statement[start..<match.range.lowerBound]))
                    start = match.range.upperBound
                } else {
                    invalid = true
                }
                return " "
            }.trimmingCharacters(in: .whitespaces)
            if invalid || claim.contains("[") || claim.contains("]") {
                warnings.append(prefix + "Invalid citation. Use a separate [n] for each selected source.")
            }
            // Repeated ordinals can delimit independent rows only when every
            // claim ends in a marker. Never discard a dangling claim or marker.
            func hasText(_ text: Substring) -> Bool { text.contains { $0.isLetter || $0.isNumber } }
            let repeated = cited.count == 1 && portions.count > 1
            let incomplete = repeated &&
                (portions.contains { !hasText($0.text) } || hasText(statement[start...]))
            if incomplete {
                warnings.append(prefix + "Place a citation after each claim and remove any stray markers.")
            }
            guard hasText(claim[...]) else { continue }
            let plain = claim.replacing("**", with: "").replacing(#/^#{1,6}\s+/#, with: "")
            let actionText = plain.lowercased().replacing("’", with: "'").replacing(#/\s+/#, with: " ")
            if unsentDisclosure(actionText) {
                // The app itself knows this. Still check any explicit citations.
                if cited.isEmpty { continue }
            } else if claimsAction(actionText) {
                let quoted = !invalid && portions.count == 1 && start == statement.endIndex
                    && attributedQuotation(claim, in: sources[portions[0].number - 1])
                if !quoted {
                    warnings.append(prefix + "No action was performed. Remove the success claim and keep drafts unsent.")
                }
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
                if cited.count == 1, excerpt.rowSupport(fact, in: plain) == .mismatch,
                   !repeated || incomplete || invalid || !portions.allSatisfy({ portion in
                       let text = String(portion.text).replacing("**", with: "")
                       return excerpt.rowSupport(Fact(text), in: text) == .matched
                   }) {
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
                for (number, text) in portions {
                    guard let excerpt = index[number] else { continue }
                    let portion = String(text)
                    let fragment = Fact(portion)
                    if !fragment.numbers.isSubset(of: excerpt.numbers) || !fragment.codes.isSubset(of: excerpt.codes)
                        || excerpt.rowSupport(fragment, in: portion) == .mismatch {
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

    /// Only complete disclosures about this draft can stand without evidence.
    /// A recipient, amount or second clause still needs normal review.
    private static func unsentDisclosure(_ text: String) -> Bool {
        text.wholeMatch(of: #/(?:(?:delivery(?: status)?|status): ?)?(?:unsent(?: draft)?|not sent|not delivered)/#) != nil
            || text.wholeMatch(of: #/(?:nothing|no (?:e-?mails?|messages?|drafts?|invites?)) (?:was|were|has been|have been) (?:sent|delivered|mailed|forwarded)/#) != nil
            || text.wholeMatch(of: #/(?:i|we) (?:(?:haven't|have not|never) sent|(?:didn't|did not) send) (?:anything|it|the (?:e-?mail|message|draft))/#) != nil
            || text.wholeMatch(of: #/(?:the |this |your )?(?:e-?mail|message|draft) (?:wasn't|was not|hasn't been|has not been) sent/#) != nil
    }

    /// The attribution and its entire quotation must be copied together.
    /// A quoted status alone, or any other clause, still needs action review.
    private static func attributedQuotation(_ claim: String, in source: SelectedSource) -> Bool {
        let attribution = #/(?:the|this) (?:source|document|manual|guide|handbook|text|excerpt|template|report) (?:says|states|reads|quotes|(?:gives|provides|shows|uses) (?:the|an|this) example):? (?:“[^“”"\[\]]+”|"[^“”"\[\]]+")/#
        guard claim.wholeMatch(of: attribution.ignoresCase()) != nil else { return false }
        func containsLine(_ text: String) -> Bool {
            text.split(whereSeparator: \.isNewline).contains { line in
                let trimmed = line.trimmingCharacters(in: .whitespaces)
                let body = trimmed.dropLast(trimmed.last == "." ? 1 : 0)
                return body.utf8.elementsEqual(claim.utf8)
            }
        }
        return containsLine(source.text)
    }

    /// A source can describe a third party's delivery, but cannot establish
    /// that the assistant sent anything on this no-tools path.
    private static func claimsAction(_ lower: String) -> Bool {
        if let delivery = ChatWriteIntent.messageDelivery(lower) { return delivery }
        let verb = #/\b(?:sent|did send|delivered|shipped|dispatched|mailed|handed (?:it )?over|emailed|forwarded|replied|scheduled|booked|created|updated|added|saved|deleted|removed|cancelled|canceled|posted|shared|submitted|moved|changed|completed)\b/#
        let firstPerson = #/\b(?:i|we)(?:'ve| have| had)? (?:now |just |already |successfully |went ahead and |gone ahead and )*$/#
        for match in lower.matches(of: verb) {
            let before = lower[..<match.range.lowerBound]
            if let subject = before.firstMatch(of: firstPerson) {
                let lead = before[..<subject.range.lowerBound]
                if lead.contains(#/\b(?:if|whether|suppose|imagine|wish|unless) $/#) { continue }
                return true
            }
            // Restrict the exception to this clause. An earlier denial or
            // conditional must not hide a separate success claim.
            if before.contains(#/\b(?:nothing|no [\w-]+) (?:was|were|has been|have been) $/#)
                || before.contains(#/\b(?:may|might|could|would|should|will) have (?:already |just )?been $/#)
                || before.contains(#/\b(?:if|whether|can't confirm|cannot confirm)\b(?: (?!but\b|and\b|yet\b)[\w-]+){0,6} $/#) {
                continue
            }
            if before.isEmpty || before == "successfully "
                || before.contains(#/(?:\b(?:was|were|is|are)|(?:\bhas|\bhave|'s) (?:now |already |just |successfully )*been) (?:now |already |just |successfully )*$/#)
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
        /// Keep "Batch A" distinct from "Zone A" and the article in "a batch".
        /// Match the complete label's UTF-8 bytes just like the inspector.
        struct Category: Hashable {
            let column: String
            let label: Data

            init?(_ column: String, _ label: String) {
                guard !column.isEmpty, column.allSatisfy(\.isLetter),
                      !label.isEmpty, label.allSatisfy(\.isLetter) else { return nil }
                self.column = column.lowercased()
                self.label = Data(label.utf8)
            }
        }

        var words = Set<String>()
        var numbers = Set<String>()
        var codes = Set<String>()
        var rows = [Fact]()
        var labels = Set<String>()
        private(set) var categoryRows = [Category: Set<Int>]()
        var values = [String: Set<String>]()

        init(_ text: String) {
            let rows = tableRows(in: text)
            for (index, row) in rows.dropFirst().enumerated() {
                let record = Fact(row.joined(separator: "\t"))
                self.rows.append(record)
                labels.formUnion(record.words)
                for (column, cell) in zip(rows[0], row) {
                    if let category = Category(column, cell) {
                        categoryRows[category, default: []].insert(index)
                    }
                }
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

        enum RowSupport { case unknown, matched, mismatch }

        static func categories(in text: String) -> [Category] {
            let tokens = text.split { $0.isWhitespace || ":=".contains($0) }.map(String.init)
            return zip(tokens, tokens.dropFirst()).compactMap { column, label in Category(column, label) }
        }

        func rowSupport(_ claim: Fact, in text: String) -> RowSupport {
            guard !rows.isEmpty, !claim.numbers.isEmpty, claim.numbers.isSubset(of: numbers) else { return .unknown }
            let names = labels.intersection(claim.words)
            let keys = codes.intersection(claim.codes)
            let matches = Self.categories(in: text).compactMap { categoryRows[$0] }
            guard !names.isEmpty || !keys.isEmpty || !matches.isEmpty else { return .unknown }
            let found = rows.enumerated().contains { index, row in
                matches.allSatisfy { $0.contains(index) } &&
                    keys.isSubset(of: row.codes) && names.isSubset(of: row.words) &&
                    claim.numbers.isSubset(of: row.numbers)
            }
            return found ? .matched : .mismatch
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
