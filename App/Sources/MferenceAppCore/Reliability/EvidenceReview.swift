import Foundation

/// One review per answer. The caller supplies single-valued fields in the
/// same time scope, disambiguated entity IDs and independent source numbers.
final class EvidenceReview {
    struct Field: Hashable {
        let subject: String?
        let property: String
    }

    enum Statement: Hashable {
        case value(String), negative, conditional(String, String)
    }

    struct Fact {
        let field: Field
        let statement: Statement
        let source: Int

        init(_ field: Field, _ statement: Statement, source: Int) {
            self.field = field
            self.statement = statement
            self.source = source
        }
    }

    enum Finding: Equatable {
        case value(String), negative, conditional(String, String), missing, conflict
        case completed(UUID, String)
    }

    struct Claim {
        let finding: Finding
        let citations: Set<Int>

        init(_ finding: Finding, _ citations: Set<Int> = []) {
            self.finding = finding
            self.citations = citations
        }
    }

    enum Issue: Equatable { case unsupported, citation, receipt, ambiguous, omitted, unexpected }
    enum Decision: Equatable {
        case accept, closed
        case correct(Field, Issue)
        case clarify(Field, Issue)
    }

    private let required: [Field]
    private let evidence: [Field: [Fact]]
    private let writes: [Field: ToolCallResult]
    private var requestedCorrection = false
    private var terminal: Decision?

    /// Writes must come from this answer's pipeline, keyed by the operation
    /// the client requested. No model text is used to create a receipt.
    init(required: [Field], facts: [Fact], writes: [Field: ToolCallResult] = [:]) {
        self.writes = writes
        self.required = required
        evidence = Dictionary(grouping: facts, by: \.field)
    }

    /// A correction is advice to the caller about one field, never permission
    /// to run a tool, replay a request or replace already-streamed prose.
    func check(_ claims: [Field: Claim]) -> Decision {
        if let terminal { return terminal }
        guard !required.isEmpty else { return .closed }
        for field in required where field.subject?.isEmpty != false || field.property.isEmpty {
            return finish(.clarify(field, .ambiguous))
        }
        for field in required {
            guard let claim = claims[field] else { return reject(field, .omitted) }
            if case let .completed(id, tool) = claim.finding {
                guard claim.citations.isEmpty, writes[field]?.confirmsWrite(id, tool: tool) == true else {
                    return reject(field, .receipt)
                }
                continue
            }
            // A recorded action must be reported via the existing receipt
            // path, even if unrelated text also mentions its outcome.
            if writes[field] != nil { return finish(.clarify(field, .receipt)) }
            let facts = evidence[field] ?? []
            if facts.contains(where: { $0.source <= 0 }) { return finish(.clarify(field, .citation)) }
            let statements = Set(facts.map(\.statement))
            let expected: Finding
            if statements.count > 1 {
                expected = .conflict
            } else {
                switch statements.first {
                case nil: expected = .missing
                case .negative: expected = .negative
                case .value(let value): expected = .value(value)
                case let .conditional(value, condition): expected = .conditional(value, condition)
                }
            }
            guard claim.finding == expected else { return reject(field, .unsupported) }
            // Reject unrelated real sources as well as invented ones. When
            // reporting a conflict the citations must cover every position.
            let cited = facts.filter { claim.citations.contains($0.source) }
            guard Set(cited.map(\.source)) == claim.citations, Set(cited.map(\.statement)) == statements else {
                return reject(field, .citation)
            }
        }
        if let extra = claims.keys.filter({ !required.contains($0) }).min(by: {
            ($0.subject ?? "", $0.property) < ($1.subject ?? "", $1.property)
        }) { return reject(extra, .unexpected) }
        terminal = .closed
        return .accept
    }

    private func reject(_ field: Field, _ issue: Issue) -> Decision {
        if requestedCorrection { return finish(.clarify(field, issue)) }
        requestedCorrection = true
        return .correct(field, issue)
    }

    private func finish(_ decision: Decision) -> Decision {
        terminal = decision
        return decision
    }
}
