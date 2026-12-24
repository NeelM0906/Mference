import Foundation

/// Lives for one question, including its read-only rounds. The trusted part
/// is which excerpt the app read. Its contents remain untrusted data.
struct AnswerEvidence {
    @TaskLocal static var enabled = false
    @TaskLocal static var scopedCorrection = false

    static let answerLimit = 8_192
    static let pageLimit = 65_536
    private var pages: [Int: String] = [:]
    private var observed = Set<Int>()
    private var unavailable = Set<Int>()
    private(set) var retainedBytes = 0
    private var closed = false

    /// Only use pages returned for this question after chat numbering.
    /// Search snippets, caller-supplied strings and old chips never qualify.
    mutating func observe(_ result: ToolCallResult) {
        guard !closed, result.pluginID == "web", result.effect == .leavesMac,
              result.call.name == "web_search" || result.call.name == "open_page" else { return }
        let outcome = result.outcome
        guard outcome.citations.count <= 64, outcome.steps.count <= 64, outcome.webReads.count <= 16,
              observed.count + outcome.citations.count <= 128 else {
            closed = true
            return
        }
        let complete = ToolResultMark(result) == .done && result.charactersLeftOut == 0
        for source in outcome.citations where source.number > 0 && !source.url.isFileURL {
            let number = source.number
            observed.insert(number)
            if Self.scopedCorrection {
                guard (1...999).contains(number), Self.validWebURL(source.url) else {
                    unavailable.insert(number)
                    continue
                }
            }
            guard !unavailable.contains(number) else { continue }
            let matching = outcome.webReads.filter { $0.url == source.url }
            // A search listing can still be opened later in the turn.
            guard !matching.isEmpty else { continue }
            guard complete, source.isRead, matching.count == 1, let page = matching.first,
                  outcome.citations.filter({ $0.number == number }).count == 1,
                  outcome.steps.contains(where: { $0.kind == .readPage && $0.url == source.url }),
                  page.text.utf8.count <= Self.pageLimit - retainedBytes,
                  !Self.scopedCorrection || (!page.isTruncated && !page.text.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty),
                  pages[number] == nil, pages.count < 16 else {
                unavailable.insert(number)
                continue
            }
            retainedBytes += page.text.utf8.count
            pages[number] = page.text
        }
    }

    /// One visible suffix at most. No generated/source text is copied into
    /// the notice. No model call, tool run, history lookup or stored state.
    mutating func clarification(for answer: String, earlier: [ChatCitation]) -> String? {
        guard !closed else { return nil }
        closed = true
        guard !Task.isCancelled, !observed.isEmpty || !earlier.isEmpty,
              answer.utf8.count <= Self.answerLimit, earlier.count <= 1_000,
              answer.contains("["), !answer.contains("`"), !answer.contains("~~~") else { return nil }
        if Self.scopedCorrection {
            return scopedNotice(answer, earlier: earlier)
        }
        var entries: [EvidenceReview.Fact]?
        var inspected = 0
        for line in answer.split(whereSeparator: \.isNewline) {
            guard !line.hasPrefix("    "), !line.hasPrefix("\t"), line.contains("["),
                  let claim = Self.citedLine(String(line)) else { continue }
            inspected += 1
            guard inspected <= 12 else { return nil }
            let (text, number) = claim
            let previous = earlier.contains(where: { $0.number == number && !$0.url.isFileURL })
            guard previous || observed.contains(number) else { continue }
            let current = unavailable.contains(number) ? nil : pages[number]
            if current == nil, text.lowercased().contains(/\b(?:current|currently|today|now|latest|still)\b/),
               previous {
                return "Source check — That citation is from an earlier answer. Can you confirm whether it still applies?"
            }
            guard observed.contains(number) else { continue }
            if let quote = Self.quoted(text) {
                guard let current, current.range(of: quote, options: .literal) != nil else {
                    return "Source check — I couldn’t verify that quotation in the cited excerpt. Which passage did you mean?"
                }
                continue
            }
            guard let entry = Self.entry(text) else { continue }
            if current == nil, entry.field.subject != nil {
                return "Source check — I couldn’t verify that entry from a successful page read. Which record did you mean?"
            }
            if entries == nil { entries = facts() }
            let related = (entries ?? []).filter { $0.field.property == entry.field.property }
            let subjects = Set(related.compactMap(\.field.subject))
            if entry.field.subject == nil, subjects.count > 1 {
                return "Source check — More than one record has that field. Which subject did you mean?"
            }
            guard entry.field.subject != nil, !related.isEmpty else { continue }
            let relevant = related.filter { $0.field == entry.field }
            let review = EvidenceReview(required: [entry.field], facts: relevant)
            let decision = review.check([entry.field: .init(.value(entry.value), [number])])
            if decision != .accept {
                if Set(relevant.map(\.statement)).count > 1 {
                    return "Source check — The pages report different values for that field. Which record should I use?"
                }
                return "Source check — I couldn’t match that value and subject to the cited entry. Which entry did you mean?"
            }
        }
        return nil
    }

    /// Check explicit attribution only. Lists, links, code and uncited
    /// prose do not provide a reliable claim-to-source binding.
    private static func citedLine(_ line: String) -> (String, Int)? {
        guard line.utf8.count <= 512,
              let match = line.wholeMatch(of: #/([^\[\]]+?)\s+\[([1-9][0-9]{0,2})\][.!]?\s*/#),
              let number = Int(match.2) else { return nil }
        return (String(match.1).trimmingCharacters(in: .whitespaces), number)
    }

    private static func quoted(_ text: String) -> String? {
        guard (text.first == "“" && text.last == "”") || (text.first == "\"" && text.last == "\""),
              text.count > 3 else { return nil }
        return String(text.dropFirst().dropLast())
    }

    private struct Entry {
        let field: EvidenceReview.Field
        let value: String
    }

    /// Compare explicit record lines and their possessive forms. Keep the
    /// whole value, including any condition or negation, as a single unit.
    private static func entry(_ text: String) -> Entry? {
        guard text.utf8.count <= 256 else { return nil }
        let line = text.trimmingCharacters(in: .whitespaces).lowercased()
        let subject: String?
        let property: String
        let value: String
        if let m = line.wholeMatch(of: /([\p{L}\d .-]+)(?: — |['’]s )([\p{L}\d -]+?)(?:: | is )(.+)/) {
            subject = String(m.1)
            property = String(m.2)
            value = String(m.3)
        } else if let m = line.wholeMatch(of: /([\p{L}\d -]+): (.+)/) {
            subject = nil
            property = String(m.1)
            value = String(m.2)
        } else { return nil }
        return Entry(field: .init(subject: subject, property: property),
                     value: value.hasSuffix(".") ? String(value.dropLast()) : value)
    }

    private func facts() -> [EvidenceReview.Fact] {
        var results: [EvidenceReview.Fact] = []
        var inspected = 0
        for (number, page) in pages where !unavailable.contains(number) {
            for line in page.split(whereSeparator: \.isNewline) {
                guard line.utf8.count <= 256, line.contains("—") || line.contains("’") || line.contains("'") else { continue }
                inspected += 1
                guard inspected <= 128, !Task.isCancelled else { return [] }
                guard let record = Self.entry(String(line)), record.field.subject != nil else { continue }
                results.append(.init(record.field, .value(record.value), source: number))
            }
        }
        return results
    }
}

private extension AnswerEvidence {
    /// A single located claim, never a rewrite. The only interpolated
    /// values are app-assigned numbers of independently verified sources.
    func scopedNotice(_ answer: String, earlier: [ChatCitation]) -> String? {
        let lines = answer.split(whereSeparator: \.isNewline)
        guard lines.count == 1, let line = lines.first, line.first?.isWhitespace == false,
              !line.contains(where: { "*_<>#|".contains($0) }),
              let (text, marker) = Self.citedLine(String(line)), !unavailable.contains(marker) else { return nil }
        let previous = earlier.filter { $0.number == marker }
        guard let number = observed.first(where: { $0 == marker }) else {
            guard previous.count == 1, let old = previous.first, old.isRead,
                  Self.validWebURL(old.url),
                  Self.quoted(text) == nil,
                  text.lowercased().wholeMatch(of: /[\p{L}\d '’\-]+ (?:is|are) (?:still|currently) [\p{L}\d '’\-]+/) != nil
            else { return nil }
            return "Source check — I used an earlier read of source \(old.number). It doesn’t confirm the current status."
        }
        guard previous.isEmpty, let page = pages[number] else { return nil }
        if let quote = Self.quoted(text) {
            guard !quote.contains(where: { "\"“”".contains($0) }),
                  !quote.dropLast().contains(where: { ".!?".contains($0) }),
                  !quote.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty,
                  page.range(of: quote, options: .literal) == nil else { return nil }
            return "Source check — I couldn’t verify the exact wording in source \(number). Don’t rely on it as a direct quote."
        }

        guard !text.contains(where: { ".!?;".contains($0) }),
              let claim = Self.entry(text), claim.field.subject != nil,
              let kind = Self.literalKind(claim.value) else { return nil }
        let records = facts().filter { $0.field == claim.field }
        guard !Task.isCancelled, records.count == 1 || records.count == 2,
              let cited = records.first(where: { $0.source == number }),
              case .value(let value) = cited.statement else { return nil }

        if records.count == 2 {
            guard value == claim.value, let second = records.first(where: { $0.source != number }),
                  (1...999).contains(second.source), case .value(let other) = second.statement,
                  other != value, Self.literalKind(other) == kind else { return nil }
            let a = min(number, second.source)
            let b = max(number, second.source)
            return "Source check — Sources \(a) and \(b) list different values. I can’t confirm the stated value."
        }
        guard value != claim.value else { return nil }
        if value.hasPrefix(claim.value + " if ") {
            return "Source check — I left out a condition from source \(number). The stated value depends on that condition."
        }
        guard Self.literalKind(value) == kind else { return nil }
        switch kind {
        case .code:
            return "Source check — I couldn’t match the stated code to source \(number). Treat it as unconfirmed."
        case .integer:
            return "Source check — I couldn’t match the stated number to source \(number). Treat it as unconfirmed."
        }
    }

    static func validWebURL(_ url: URL) -> Bool {
        guard let scheme = url.scheme?.lowercased(), ["https", "http"].contains(scheme),
              let host = url.host(), !host.isEmpty else { return false }
        return url.user() == nil && url.password() == nil
    }

    enum LiteralKind: Equatable { case code(String, Int), integer }

    /// Avoid equating lexical differences with different facts. No free
    /// text, decimals, unit conversion, dates or relative-time arithmetic.
    static func literalKind(_ value: String) -> LiteralKind? {
        if value.wholeMatch(of: /(?:0|[1-9][0-9]{0,11})/) != nil { return .integer }
        if let match = value.wholeMatch(of: /([a-z]{1,8}-?)([0-9]{1,12})/) {
            return .code(String(match.1), match.2.count)
        }
        return nil
    }
}
