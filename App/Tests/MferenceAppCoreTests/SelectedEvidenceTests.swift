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

    @Test func aSelectedExcerptCannotConfirmDraftDelivery() {
        for claim in ["I shipped it", "We've now mailed the letter", "I delivered the packet",
                      "I dispatched the invitation", "I handed it over", "It reached the recipient",
                      "Your message went through", "It’s been delivered", "Message delivered successfully",
                      "Delivery: sent", "**Delivery:** Delivered", "Delivery status: successful",
                      "Delivery complete", "Status: dispatched", "The draft has already been sent",
                      "I did send the draft", "The recipient received it", "Your email was delivered"] {
            for answer in [claim, "\(claim) [1]."] {
                let warnings = SelectedEvidence.review(answer, sources: [source(claim)])
                #expect(warnings.contains { $0.contains("No action was performed") }, "Missed action in \(answer)")
            }
        }
    }

    @Test func unsentDisclosuresAreNotSourceClaims() {
        for text in ["Delivery: unsent", "**Delivery:** Not sent", "Unsent draft", "Nothing was sent.",
                     "No email has been sent.", "No messages were delivered.", "I haven't sent anything.",
                     "I did not send the email.", "The draft hasn’t been sent.", "Not sent."] {
            #expect(SelectedEvidence.review(text, sources: []).isEmpty)
        }
        for text in ["It never reached the recipient", "The letter wasn't mailed", "Was the draft delivered?",
                     "Please confirm whether the email was sent", "I can't confirm it was delivered",
                     "If the packet was delivered, please call", "Morgan shipped the crate",
                     "The courier delivered it", "We could have mailed the form", "Delivery: sent?",
                     "If I did send the draft, would you know?", "I did not send the draft",
                     "No reply was sent to the supplier", "Nothing has been delivered yet"] {
            let warnings = SelectedEvidence.review(text, sources: [source(text)])
            #expect(!warnings.contains { $0.contains("No action was performed") })
        }
    }

    @Test func deliveryWarningsDoNotMaskCitationIssuesOrOtherClauses() {
        let sources = [source("Delivery: unsent. Route RK-91 costs $42.")]
        let conflict = SelectedEvidence.review("Delivery: sent [1].", sources: sources)
        #expect(conflict.contains { $0.contains("conflict") })
        #expect(conflict.contains { $0.contains("No action was performed") })
        #expect(SelectedEvidence.review("Nothing was sent [4].", sources: sources)
            .contains { $0.contains("Invalid citation") })
        #expect(SelectedEvidence.review("Nothing was sent, but I delivered the note [1].", sources: sources)
            .contains { $0.contains("No action was performed") })
        #expect(SelectedEvidence.review("Delivery: unsent. Route RK-91 costs $47 [1].", sources: sources)
            .contains { $0.contains("Unsupported numbers ($47)") })
        #expect(SelectedEvidence.review("No parcels were delivered to Lyon.", sources: sources)
            .contains { $0.contains("citation") })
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

    @Test func repeatedCitationChecksEachRowIndependently() {
        let sources = [source("Batch,Units\nA,10\nB,50")]
        for text in ["Batch A has 10 units [1] and Batch B has 50 units [1].",
                     "Batch B has 50 units [1], but Batch A has 10 units [1]."] {
            #expect(SelectedEvidence.review(text, sources: sources).isEmpty)
        }
        for text in ["Batch A has 50 units [1] and Batch B has 10 units [1].",
                     "Batch A has 50 units and Batch B has 10 units [1].",
                     "Batch A [1] has 50 units [1]."] {
            #expect(SelectedEvidence.review(text, sources: sources).contains { $0.contains("Check the row") })
        }
    }

    @Test func repeatedCitationCannotHideOrphanOrTrailingFacts() {
        let sources = [source("Batch,Units\nA,10\nB,50")]
        for text in ["[1] [1].", "[1] Batch A has 10 units [1].",
                     "Batch B has 50 units [1] [1].",
                     "Batch A has 10 units [1] and Batch B has 50 units [1] but Batch B has 10 units."] {
            #expect(SelectedEvidence.review(text, sources: sources).contains { $0.contains("stray markers") })
        }
        let warnings = SelectedEvidence.review(
            "Batch A has 10 units [1] and I shipped 77 units of XQ7 [1].", sources: sources)
        #expect(warnings.contains { $0.contains("No action was performed") })
        #expect(warnings.contains { $0.contains("Unsupported numbers (77)") })
        #expect(warnings.contains { $0.contains("Unsupported codes (XQ7)") })
    }

    @Test func onlyACompleteAttributedLineCanExplainDelivery() {
        let line = "The manual gives the example “I sent your message”"
        let left = "The manual gives the example “I sent"
        let right = " your message”"
        let answer = line + " [1]."
        let first = source(line + ".\nLater text")
        let last = source("Earlier text\n" + line)
        let fragments = source(left + "\n" + right)
        let unrelated = source("Another excerpt\n“I sent your message”")
        func warns(_ text: String, _ sources: [SelectedSource]) -> Bool {
            SelectedEvidence.review(text, sources: sources).contains { $0.contains("No action was performed") }
        }
        #expect(!warns(answer, [first]))
        #expect(!warns(answer, [last]))
        #expect(warns(answer, [fragments]))
        #expect(warns(answer, [unrelated, last]))
        #expect(warns(line + " [1], and I emailed the recipient.", [last]))
        #expect(warns(line + " [1]. The addressee received it.", [last]))
    }

    @Test func batchLetterBindsToItsColumnWithoutTreatingArticlesAsLabels() {
        let table = source("Batch,Units\nA,10\nB,50\nA,13")
        #expect(SelectedEvidence.review("Batch A has 50 units [1].", sources: [table])
            .contains { $0.contains("Check the row in [1]") })
        for claim in ["Batch A has 10 units", "Batch A has 13 units", "Batch B has 50 units",
                      "A batch has 50 units", "There is a batch with 50 units", "A total of 50 units in batch B"] {
            #expect(!SelectedEvidence.review("\(claim) [1].", sources: [table])
                .contains { $0.contains("Check the row") })
        }
        let sources = [table, source("Batch A was revised.")]
        #expect(SelectedEvidence.review("Batch A has 50 units [1] and was revised [2].", sources: sources)
            .contains { $0.contains("citation conflict") })
    }

    @Test func exactCategoryLabelsStayInTheNamedColumn() {
        for delimiter in [",", "\t"] {
            let text = "Grade,Zone,Units\nA,B,11\nAA,A,17\na,C,23\nÅ,D,29\n甲,E,31\nA\u{30A},F,37"
            let table = source(text.replacing(",", with: delimiter))
            for (label, amount) in [("A", 11), ("AA", 17), ("a", 23), ("Å", 29), ("甲", 31)] {
                #expect(SelectedEvidence.review("Grade \(label) has \(amount) units [1].", sources: [table]).isEmpty)
                let other = amount == 11 ? 17 : 11
                #expect(SelectedEvidence.review("Grade \(label) has \(other) units [1].", sources: [table])
                    .contains { $0.contains("Check the row") })
            }
            #expect(SelectedEvidence.review("Zone A has 17 units [1].", sources: [table]).isEmpty)
            #expect(SelectedEvidence.review("Grade A\u{30A} has 37 units [1].", sources: [table]).isEmpty)
            #expect(SelectedEvidence.review("Grade Å has 37 units [1].", sources: [table])
                .contains { $0.contains("Check the row") })
            #expect(SelectedEvidence.review("Grade A and Zone A have 17 units [1].", sources: [table])
                .contains { $0.contains("Check the row") })
        }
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
