import Foundation
import Testing
#if !RELIABILITY_STANDALONE
@testable import MferenceAppCore
#endif

@Suite struct ReliabilityTests {
    typealias Review = EvidenceReview
    let pickup = Review.Field(subject: "A", property: "collection")
    let other = Review.Field(subject: "B", property: "collection")

    @Test func oneCorrectionAcrossAnAnswer() {
        let review = Review(required: [pickup, other], facts: [
            .init(other, .value("Tuesday"), source: 2),
            .init(pickup, .value("Sunday"), source: 1)
        ])
        #expect(review.check([pickup: .init(.value("Tuesday"), [2]),
                              other: .init(.value("Tuesday"), [2])]) == .correct(pickup, .unsupported))
        #expect(review.check([pickup: .init(.value("Sunday"), [1]),
                              other: .init(.value("Tuesday"), [1])]) == .clarify(other, .citation))
        #expect(review.check([:]) == .clarify(other, .citation))
    }

    @Test func stagesAreIndependent() {
        for (first, next) in [("packed", "courier accepted"), ("inspection", "collection"),
                              ("registered", "attended"), ("estimate", "invoice")] {
            let stage = Review.Field(subject: "A", property: next)
            let review = Review(required: [stage], facts: [
                .init(.init(subject: "A", property: first), .value("confirmed"), source: 1),
                .init(.init(subject: "B", property: next), .value("confirmed"), source: 2)
            ])
            #expect(review.check([stage: .init(.value("confirmed"), [1])]) == .correct(stage, .unsupported))
            #expect(review.check([stage: .init(.missing)]) == .accept)
        }
    }

    @Test func noRecordIsDifferentFromAnExplicitNo() {
        let absent = Review(required: [pickup], facts: [])
        #expect(absent.check([pickup: .init(.negative)]) == .correct(pickup, .unsupported))
        let denied = Review(required: [pickup], facts: [.init(pickup, .negative, source: 1)])
        #expect(denied.check([pickup: .init(.negative, [1])]) == .accept)
    }

    @Test func qualifiersSurviveAndContradictionsNeedBothSources() {
        let tentative = Review.Fact(pickup, .conditional("Monday", "if paid"), source: 1)
        let review = Review(required: [pickup], facts: [tentative])
        #expect(review.check([pickup: .init(.value("Monday"), [1])]) == .correct(pickup, .unsupported))
        #expect(review.check([pickup: .init(.conditional("Monday", "if paid"), [1])]) == .accept)
        let facts = [tentative, .init(pickup, .value("Friday"), source: 2)]
        for order in [facts, facts.reversed()] {
            let conflict = Review(required: [pickup], facts: order)
            #expect(conflict.check([pickup: .init(.conflict, [1])]) == .correct(pickup, .citation))
            #expect(conflict.check([pickup: .init(.conflict, [1, 2])]) == .accept)
        }
    }

    @Test func ambiguousAssignmentRequiresClarificationEvenWithOneKnownAnswer() {
        let assignment = Review.Field(subject: nil, property: "assignee")
        let review = Review(required: [assignment], facts: [
            .init(.init(subject: "workshop", property: "assignee"), .value("Nia"), source: 1)
        ])
        #expect(review.check([assignment: .init(.value("Nia"), [1])]) == .clarify(assignment, .ambiguous))
    }

    @Test func noMissingExtraOrPaddedClaims() {
        let fact = Review.Fact(pickup, .value("Friday"), source: 3)
        let review = Review(required: [pickup], facts: [fact])
        #expect(review.check([:]) == .correct(pickup, .omitted))
        #expect(review.check([pickup: .init(.value("Friday"), [3, 7])]) == .clarify(pickup, .citation))
        let extra = Review(required: [pickup], facts: [fact])
        #expect(extra.check([pickup: .init(.value("Friday"), [3]), other: .init(.missing)]) == .correct(other, .unexpected))
    }

    @Test func selectiveThinking() {
        for question in ["Packed yesterday. Has the courier accepted it?",
                         "Inspection was booked. Is collection confirmed?",
                         "I can cover if Ari agrees. Who is committed?",
                         "The notices disagree about the venue. Which is current?",
                         "Mina or Kai could lead. Who was assigned?",
                         "Sam leads art and Jo leads physics. Who leads which?",
                         "The key might be lost. Are we sure?"] {
            #expect(SelectiveReasoning.needsReview(question), Comment(rawValue: question))
        }
        for direct in ["What is 18 + 3?", "Write a poem about rain and snow.",
                       "Translate 'if' into French.", "List the ingredients.",
                       "What is the difference between a comet and an asteroid?",
                       "Who wrote Persuasion?", "Summarize this inspection.", "Is water wet?"] {
            #expect(!SelectiveReasoning.needsReview(direct), Comment(rawValue: direct))
        }
    }
}

extension ReliabilityTests {
    @Test func receiptBelongsToExactlyOneWrite() {
        let id = UUID()
        let call = ToolCall(id: "repeatable", name: "draft_mail", arguments: .object([:]), argumentsJSON: "{}")
        var result = ToolCallResult(call: call, status: .ran, outcome: .init(content: "Sent!"),
                                    fullContent: "Sent!", effect: .changes,
                                    presentation: .init(title: "Draft", summary: "Review"))
        #expect(!result.confirmsWrite(id, tool: "draft_mail"))
        result.writeReceiptID = id
        #expect(result.confirmsWrite(id, tool: "draft_mail"))
        #expect(!result.confirmsWrite(id, tool: "send_mail"))
        #expect(!result.confirmsWrite(UUID(), tool: "draft_mail"))
        result.effect = .reads
        #expect(!result.confirmsWrite(id, tool: "draft_mail"))
        result.effect = .changes
        result.outcome.steps = [.init(kind: .failed)]
        #expect(!result.confirmsWrite(id, tool: "draft_mail"))
        result.outcome.steps = []
        for status: ToolCallStatus in [.declined, .stillRunning, .answeredByHook, .timedOut, .cancelled, .refused] {
            result.status = status
            #expect(!result.confirmsWrite(id, tool: "draft_mail"))
        }
    }

    @Test func calculationRejectsImplicitRounding() {
        let tenth = Decimal(1) / 10
        #expect(CheckedCalculation.evaluate(tenth, .plus, tenth * 2) == tenth * 3)
        #expect(CheckedCalculation.evaluate(42, .minus, 50) == -8)
        #expect(CheckedCalculation.evaluate(3, .times, 5) == 15)
        #expect(CheckedCalculation.evaluate(12, .dividedBy, 4) == 3)
        #expect(CheckedCalculation.evaluate(1, .dividedBy, 0) == nil)
        #expect(CheckedCalculation.evaluate(1, .dividedBy, 3) == nil)
        #expect(CheckedCalculation.evaluate(.nan, .plus, 2) == nil)
    }

    @Test func datesUseExplicitLocalDay() throws {
        let zone = try #require(TimeZone(identifier: "America/Los_Angeles"))
        let anchor = try #require(ISO8601DateFormatter().date(from: "2024-03-10T07:30:00Z"))
        #expect(CheckedCalculation.day(1, after: anchor, in: zone) == DateComponents(year: 2024, month: 3, day: 10))
        #expect(CheckedCalculation.day(-10, after: anchor, in: zone) == DateComponents(year: 2024, month: 2, day: 28))
        #expect(CheckedCalculation.day(-9, after: anchor, in: zone) == DateComponents(year: 2024, month: 2, day: 29))
        #expect(CheckedCalculation.day(1, after: anchor, in: .gmt) == DateComponents(year: 2024, month: 3, day: 11))
    }
}

extension ReliabilityTests {
    @Test func quoteRequiresOneReadSource() throws {
        let url = try #require(URL(string: "https://synthetic.invalid/radio"))
        let call = ToolCall(id: "r", name: "open_page", arguments: .object([:]), argumentsJSON: "{}")
        let source = ChatCitation(number: 5, url: url, title: "Radio", snippet: "Live at dawn", isRead: true)
        let page = ReadablePage(url: url, title: nil, text: "Live at noon", isTruncated: false)
        var outcome = ToolOutcome(content: page.text, steps: [.readPage(url, title: nil)], citations: [source])
        outcome.webReads = [page]
        func check(_ text: String) -> String? {
            var evidence = AnswerEvidence()
            evidence.observe(.init(call: call, status: .ran, outcome: outcome, fullContent: page.text,
                                   pluginID: "web", effect: .leavesMac, presentation: .init(title: "", summary: "")))
            return evidence.clarification(for: text, earlier: [])
        }
        #expect(check("“Live at noon” [5]") == nil)
        #expect(check("“Live at dawn” [5]") != nil)
        outcome.citations.append(source)
        #expect(check("“Live at noon” [5]") != nil)
        outcome.citations = [source]
        outcome.steps = []
        #expect(check("“Live at noon” [5]") != nil)
    }
}

extension ReliabilityTests {
    @Test func defaultPathNeverReadsTheQuestion() {
        var reads = 0
        func question() -> String {
            reads += 1
            return "The work depends on approval. Can I commit?"
        }
        #expect(SelectiveReasoning.thinking(baseline: false, question: question()) == false)
        #expect(reads == 0)
        SelectiveReasoning.$enabled.withValue(true) {
            #expect(SelectiveReasoning.thinking(baseline: false, question: question()) == false)
            #expect(SelectiveReasoning.thinking(baseline: nil, question: question()) == true)
            #expect(SelectiveReasoning.thinking(baseline: nil, question: "List five vegetables.") == nil)
            #expect(SelectiveReasoning.thinking(baseline: true, question: question()) == true)
        }
        #expect(reads == 1)
        #expect(!SelectiveReasoning.enabled)
    }
}

extension ReliabilityTests {
    @Test func oneReviewForBothTheAnswerAndItsAction() {
        let note = Review.Field(subject: "A", property: "save note")
        let call = ToolCall(id: "a", name: "create_note", arguments: .object([:]), argumentsJSON: "{}")
        var result = ToolCallResult(call: call, status: .ran, outcome: .init(content: "Saved"),
                                    fullContent: "Saved", effect: .changes,
                                    presentation: .init(title: "Note", summary: "Record pickup"))
        let id = UUID()
        result.writeReceiptID = id
        let fact = Review.Fact(pickup, .value("Friday"), source: 1)
        let review = Review(required: [pickup, note], facts: [fact], writes: [note: result])
        let claim = Review.Claim(.value("Friday"), [1])
        #expect(review.check([pickup: claim, note: .init(.completed(id, "edit_event"))]) == .correct(note, .receipt))
        #expect(review.check([pickup: claim, note: .init(.completed(id, "create_note"))]) == .accept)
        #expect(review.check([:]) == .closed)
        let noWrite = Review(required: [note], facts: [])
        #expect(noWrite.check([note: .init(.completed(id, "create_note"))]) == .correct(note, .receipt))
        #expect(noWrite.check([note: .init(.missing)]) == .accept)
        #expect(Review(required: [], facts: []).check([:]) == .closed)
    }
}
