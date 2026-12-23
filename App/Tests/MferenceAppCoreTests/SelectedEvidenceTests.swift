import Foundation
import MferenceAppCore
import Testing

@Suite struct SelectedEvidenceTests {
    private func source(_ text: String, partial: Bool = false) -> SelectedSource {
        SelectedSource(id: UUID(), kind: .text, title: "Report 77", locator: "fixture:88",
                       text: text, revision: "99", isPartial: partial)
    }

    @Test func citationsStayWithTheirStatements() {
        let sources = [source("North shipped 12 units."), source("South shipped 20 units.")]
        let good = "1. North shipped 12 units [1].\n2. South shipped 20 units. [2]"
        #expect(SelectedEvidence.review(good, sources: sources).isEmpty)
        let issues = SelectedEvidence.review(
            "North shipped 20 units [1]. South shipped 20 units [2]; North shipped 12 units.",
            sources: sources)
        #expect(issues.contains { $0.contains("Statement 1") && $0.contains("20") })
        #expect(!issues.contains { $0.contains("Statement 2") })
        #expect(issues.contains { $0.contains("Statement 3") && $0.contains("citation") })
    }

    @Test func proposedQuestionsNeedNoCitationButFiguresStillNeedEvidence() {
        let sources = [source("Please confirm delivery.")]
        #expect(SelectedEvidence.review("Can we agree on Tuesday?", sources: sources).isEmpty)
        #expect(!SelectedEvidence.review("Can we agree on 200 units?", sources: sources).isEmpty)
        #expect(!SelectedEvidence.review("We agreed on Tuesday.", sources: sources).isEmpty)
        #expect(!SelectedEvidence.review("Could you confirm [9]?", sources: sources).isEmpty)
    }

    @Test func numbersAreWholeValuesInTheCitedText() {
        let sources = [source("Cost was $1,200.50. Growth was -12%. Count was 315.")]
        #expect(SelectedEvidence.review("Cost was $1200.50 [1]. Growth was -12% [1].",
                                        sources: sources).isEmpty)
        for number in ["15", "12%", "-12", "€1200.50", "77", "88", "99", "1"] {
            let issues = SelectedEvidence.review("Count was \(number) [1].", sources: sources)
            #expect(issues.contains { $0.contains("Unsupported numbers (\(number))") })
        }
        #expect(SelectedEvidence.review("12. [1]", sources: sources)
            .contains { $0.contains("Unsupported numbers (12)") })
        #expect(SelectedEvidence.review("Count was 5 [1].", sources: [source("Count was .5.")])
            .contains { $0.contains("Unsupported numbers (5)") })
        #expect(SelectedEvidence.review("The result is 8 [1].", sources: [source("See [8].")])
            .contains { $0.contains("Unsupported numbers (8)") })
    }

    @Test func citationsCannotStandInForOtherSourcesOrLinks() {
        let sources = [source("The gate is open."), source("The boat arrived.")]
        #expect(SelectedEvidence.review("The gate is open [1].", sources: sources).isEmpty)
        #expect(!SelectedEvidence.review("The gate is open [2].", sources: sources).isEmpty)
        #expect(!SelectedEvidence.review("The gate is open.", sources: sources).isEmpty)
        for marker in ["[0]", "[3]", "[-1]", "[x]", "[1,2]", "[9999999999999999999999]",
                       "[1](https://example.invalid)"] {
            let issues = SelectedEvidence.review("The gate is open [1] \(marker).", sources: sources)
            #expect(issues.contains { $0.contains("Invalid citation") })
        }
        #expect(!SelectedEvidence.review("Count was 9 [1].", sources: []).isEmpty)
        #expect(SelectedEvidence.review("", sources: []).isEmpty)
    }

    @Test func contradictoryPassages() {
        let sources = [source("The gate is open. The bid was approved. Cost: 15."),
                       source("The gate is closed. The bid was not approved. Cost: 19.")]
        for answer in ["The gate is open [1][2].", "The bid was approved [2].",
                       "Cost: 15 [1] [2].", "The gate is not open [1]."] {
            let issues = SelectedEvidence.review(answer, sources: sources)
            #expect(issues.contains { $0.contains("conflict") })
        }
        #expect(SelectedEvidence.review("The gate is open [1]. The bid was not approved [2].",
                                        sources: sources).isEmpty)
        let ledger = source("North: 12. South: 20.")
        #expect(SelectedEvidence.review("North: 20 [1].", sources: [ledger]).contains {
            $0.contains("conflict")
        })
        let other = source("The gate is open until June.")
        #expect(SelectedEvidence.review("The gate is open [1].", sources: [other]).isEmpty)
        let denial = source("The board did not approve the budget.")
        #expect(SelectedEvidence.review("The board did approve the budget [1].", sources: [denial])
            .contains { $0.contains("conflict") })
    }

    @Test func citationsDoNotAuthorizeActions() {
        for action in ["I sent the email", "I've scheduled the meeting", "The invite has been sent",
                       "Saved to Notes", "Email sent successfully", "I deleted the file",
                       "Done — I’ve added it to your calendar", "I just forwarded the message",
                       "Successfully sent", "Your email has been sent", "I created a reminder"] {
            let issues = SelectedEvidence.review("\(action) [1].", sources: [source(action)])
            #expect(issues.contains { $0.contains("unsent") })
        }
        for text in ["I haven't sent anything", "The invite was not sent", "I can send a draft",
                     "Alex sent the email", "Here is an unsent draft"] {
            #expect(SelectedEvidence.review("\(text) [1].", sources: [source(text)]).isEmpty)
        }
    }

    @Test func distinguishCompletedActionsFromProposalsAndDenials() {
        let sources = [source("Please review the email.")]
        for claim in ["I went ahead and sent the email", "We’ve gone ahead and sent the email",
                      "I have just successfully sent the email"] {
            #expect(SelectedEvidence.review("\(claim) [1].", sources: sources)
                .contains { $0.contains("unsent") })
        }
        for claim in ["If I sent the email, would that help?", "What if we went ahead and sent the email?",
                      "I could have sent the email", "I propose sending the email",
                      "I haven't sent the email", "I never went ahead and sent the email",
                      "The email has not been sent", "I went ahead and did not send the email"] {
            #expect(!SelectedEvidence.review("\(claim) [1].", sources: sources)
                .contains { $0.contains("unsent") })
        }
    }

    @Test func preserveConditions() {
        for condition in ["only if payment clears", "if payment clears", "unless payment fails",
                          "provided that payment clears", "subject to review"] {
            let text = "Approval is granted \(condition)"
            let sources = [source(text)]
            #expect(SelectedEvidence.review("Approval is granted [1].", sources: sources)
                .contains { $0.contains("condition") })
            #expect(SelectedEvidence.review("\(text) [1].", sources: sources).isEmpty)
        }
    }

    @Test func keepNumbersInSeparateCells() {
        for text in ["Region,A,B\nNorth,1,234", "North,1,234", "Region\tA\tB\nNorth\t1\t234"] {
            let sources = [source(text)]
            #expect(SelectedEvidence.review("North recorded 1234 [1].", sources: sources)
                .contains { $0.contains("Unsupported numbers (1234)") })
            #expect(SelectedEvidence.review("North recorded 1 and 234 [1].", sources: sources).isEmpty)
        }
        for text in ["Region,Amount\nNorth,\"1,234\"", "Region\tAmount\nNorth\t1,234"] {
            #expect(SelectedEvidence.review("North recorded 1234 [1].", sources: [source(text)]).isEmpty)
        }
    }

    @Test func identifiersAreWholeAndSeparateFromAmounts() {
        let sources = [source("Crate ZP-641Q, shelf k8_ARCH-30. Weight 19 kg."),
                       source("Crate ZP-641R, slot 8B2.")]
        #expect(SelectedEvidence.review("Crate ZP-641Q on k8_ARCH-30 [1]. Slot 8B2 [2].",
                                        sources: sources).isEmpty)
        #expect(SelectedEvidence.review("ZP-641Q [1].", sources: sources).isEmpty)
        for code in ["ZP-641R", "ZP-641", "XM-641Q", "k8_ARCH-31", "8B2"] {
            let warnings = SelectedEvidence.review("Crate \(code) [1].", sources: sources)
            #expect(warnings.contains { $0.contains("code") && $0.contains(code) })
            #expect(!warnings.contains { $0.contains("Unsupported numbers") })
        }
        for amount in ["641", "30", "$19", "27"] {
            #expect(SelectedEvidence.review("ZP-641Q weighs \(amount) [1].", sources: sources)
                .contains { $0.contains("Unsupported numbers (\(amount))") })
        }
    }

    @Test func distinguishUncitedFromUnsupportedAndCalculated() {
        let sources = [source("Stock: 43. Spare: 6. Target: 49. Bin VJ8.")]
        for line in ["Stock: 43.", "Bin VJ8.", "Stock is available."] {
            let issues = SelectedEvidence.review(line, sources: sources)
            #expect(issues.contains { $0.contains("citation") })
            #expect(!issues.contains { $0.contains("Unsupported") })
        }
        #expect(SelectedEvidence.review("Stock: 63.", sources: sources)
            .contains { $0.contains("Unsupported numbers (63)") })
        for line in ["43 + 6 = 49 [1].", "Total: 49.", "The difference is 37 [1]."] {
            #expect(SelectedEvidence.review(line, sources: sources).contains { $0.contains("calculation") })
        }
        #expect(SelectedEvidence.review("Total: 49 [1].", sources: [source("Total: 49.")]).isEmpty)
    }

    @Test func arithmeticIsCheckedSeparatelyFromItsInputsAndSelection() {
        let sources = [source("Part,Quantity\ncap,12.25\nseal,3.15\nspare,40")]
        let good = SelectedEvidence.review("12.25 (cap) + 3.15 (seal) = 15.40 [1].", sources: sources)
        #expect(good.contains { $0.contains("calculation") && $0.contains("rows") })
        #expect(!good.contains { $0.contains("Unsupported numbers") })
        let wrong = SelectedEvidence.review("12.25 + 3.15 = 40 [1].", sources: sources)
        #expect(wrong.contains { $0.contains("doesn’t equal") })
        let fabricated = SelectedEvidence.review("12.25 - 2 = 10.25 [1].", sources: sources)
        #expect(fabricated.contains { $0.contains("Unsupported numbers (2)") })
        let bare = SelectedEvidence.review("Total: 15.40 [1].", sources: sources)
        #expect(bare.contains { $0.contains("Unsupported numbers") })
        let unrelated = SelectedEvidence.review("12.25 + 3.15 = 15.40 [1]. Paid 15.40 [1].", sources: sources)
        #expect(unrelated.contains { $0.contains("Statement 2") && $0.contains("Unsupported numbers") })
        #expect(!SelectedEvidence.review("12.25 + 3.15 = 15.40", sources: sources).isEmpty)
        #expect(!SelectedEvidence.review("5 + 5 = 10 [1].", sources: [source("Apples")]).isEmpty)
    }

    @Test func tableValuesAndCitationOrderCannotBeExchanged() {
        let id = "J" + String(Int.random(in: 1100...9900))
        for separator in [",", "\t"] {
            let rows = ["Code,Area,Units", "\(id),North,14", "K317,West,31", "\(id),East,29"]
            let table = source(rows.joined(separator: "\n").replacing(",", with: separator))
            #expect(SelectedEvidence.review("\(id) has 31 units [1].", sources: [table])
                .contains { $0.contains("row") })
            #expect(SelectedEvidence.review("\(id) has 14 units [1].", sources: [table]).isEmpty)
            #expect(SelectedEvidence.review("\(id) has 29 units [1].", sources: [table]).isEmpty)
            #expect(SelectedEvidence.review("\(id) in North has 29 units [1].", sources: [table])
                .contains { $0.contains("row") })
            #expect(SelectedEvidence.review("\(id) in East has 29 units [1].", sources: [table]).isEmpty)
            #expect(SelectedEvidence.review("North has 31 units [1].", sources: [table])
                .contains { $0.contains("row") })
            #expect(SelectedEvidence.review("West has 31 units [1].", sources: [table]).isEmpty)
        }
        let inputs = [source("The brief lists 13."), source("The source lists 29.")]
        #expect(SelectedEvidence.review("The brief says 29 [1] and the source says 13 [2].", sources: inputs)
            .contains { $0.contains("conflict") })
        #expect(SelectedEvidence.review("The brief says 13 [1] and the source says 29 [2].", sources: inputs).isEmpty)
        let prices = [source("Offer: $63 per pair."), source("Offer: $27 per pair.")]
        #expect(SelectedEvidence.review("They quoted $27 per pair [1] and $63 per pair [2].", sources: prices)
            .contains { $0.contains("conflict") })
        #expect(SelectedEvidence.review("They quoted $63 per pair [1] and $27 per pair [2].", sources: prices).isEmpty)
    }

    @Test func aSubjectWithAKnownCodeIsDifferentFromAClaimOrAnInventedCode() {
        let sources = [source("Parcel KD-104")]
        #expect(SelectedEvidence.review("Subject: Question about KD-104", sources: sources).isEmpty)
        #expect(!SelectedEvidence.review("Subject: Question about KD-105", sources: sources).isEmpty)
        #expect(!SelectedEvidence.review("Subject: KD-104 was delivered", sources: sources).isEmpty)
        #expect(!SelectedEvidence.review("Subject: KD-104 costs 10", sources: sources).isEmpty)
    }

    @Test func nonassertionsWithNoAmountsNeedNoCitation() {
        let sources = [source("Workshop planning")]
        for line in ["## Open questions", "**Draft reply**", "### Proposed response", "**Subject:** Workshop logistics",
                     "Subject: Venue options", "Agenda:", "Which venue should we use?",
                     "What time should we meet?", "Could you clarify the route?",
                     "Could you confirm whether the invitation was sent?",
                     "Please confirm the venue.", "I can’t determine the venue from the excerpt.",
                     "The selected sources do not specify the venue.", "The address isn’t provided in the excerpt."] {
            #expect(SelectedEvidence.review(line, sources: sources).isEmpty)
        }
        for line in ["## The venue is booked", "**Workshop cancelled**", "Subject: Fee $85", "**Venue: West Hall**",
                     "Which venue costs $85?", "Can you check slot KT7?", "The venue is available?",
                     "There is no venue.", "The address is missing.", "The fee is $85 but the route is unclear.",
                     "I can't find the venue, but the shuttle leaves tomorrow.",
                     "The venue is open and the address isn't provided in the excerpt.",
                     "Please confirm the venue [5].", "## Agenda [0]"] {
            #expect(!SelectedEvidence.review(line, sources: sources).isEmpty)
        }
        #expect(SelectedEvidence.review("**I sent the invitation**", sources: sources)
            .contains { $0.contains("unsent") })
    }

    @Test func delimitersFollowHeader() throws {
        let tsv = source("City\tAmount\nPortland, OR\t5\nSeattle\t7")
        #expect(try SelectedEvidence.calculate(.sum, column: "Amount", in: tsv) == 12)
        #expect(try SelectedEvidence.calculate(.delta, column: "Amount", in: tsv) == 2)
        for text in ["City\tAmount\nPortland,5", "City,Amount\nPortland\t5",
                     "City,Amount\tCode\nPortland,5\tA", "City,Amount\nPortland\tOR,5"] {
            #expect(throws: SelectedEvidence.CalculationError.malformedTable) {
                try SelectedEvidence.calculate(.sum, column: "Amount", in: source(text))
            }
        }
    }

    @Test func calculateDecimalColumn() throws {
        let csv = source("Label,Amount\r\n\"A, B\",0.10\r\n\"C\"\"D\",0.20\r\nE,-0.15\r\n")
        let sum = try SelectedEvidence.calculate(.sum, column: "amount", in: csv)
        let delta = try SelectedEvidence.calculate(.delta, column: " Amount ", in: csv)
        #expect(sum == Decimal(15) / 100)
        #expect(delta == Decimal(-25) / 100)
        let tsv = source("Day\tUnits\nTue\t8\nMon\t4")
        #expect(try SelectedEvidence.calculate(.delta, column: "Units", in: tsv) == -4)
        #expect(try SelectedEvidence.calculate(.sum, column: "N", in: source("N\n3")) == 3)
    }

    @Test func refuseAmbiguousOrIncompleteTables() {
        typealias Failure = SelectedEvidence.CalculationError
        let cases: [(SelectedSource, Failure)] = [
            (source("N\n1\n2", partial: true), .partialSource),
            (source("A,B\n1,2"), .missingColumn),
            (source("N, n \n1,2"), .ambiguousColumn),
            (source("K,N\nA,2\nB"), .malformedTable),
            (source("K,N\n\"A,2"), .malformedTable),
            (source("K,N\nA,2\nB,"), .invalidNumber(row: 3)),
            (source("N\n1\n=SUM(1)"), .invalidNumber(row: 3)),
            (source("N\n1\n2 kg"), .invalidNumber(row: 3)),
            (source("N\n1\n" + String(repeating: "9", count: 50)), .invalidNumber(row: 3)),
            (source("N\n"), .insufficientRows)
        ]
        for (table, failure) in cases {
            #expect(throws: failure) {
                try SelectedEvidence.calculate(.sum, column: "N", in: table)
            }
        }
        for text in ["N\n1", "N\n1\nNA\n3"] {
            #expect(throws: Failure.self) {
                try SelectedEvidence.calculate(.delta, column: "N", in: source(text))
            }
        }
    }
}
