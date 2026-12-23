import Testing
@testable import MferenceAppCore

struct RestoredCalculationTests {
    private let draft = "I prepared a draft. I didn’t send it."

    private func result(_ request: String, _ prose: String, status: String? = nil,
                        field: String? = "draft_mail") -> String {
        ChatWriteIntent.RestoredActions(status: status ?? draft, fieldTool: field, request: request).answer(prose)
    }

    @Test func verifiedIndependentArithmeticCanSurviveARewrite() {
        for (expression, reply) in [
            ("eight times nine", "Eight times nine is 72."),
            ("5 minus 17", "5 minus 17 is -12."),
            ("sixteen divided by two", "Sixteen divided by two is 8."),
            ("74 plus 9", "74 plus 9 = 83.")
        ] {
            let request = "Draft an email about the stockroom and calculate \(expression)."
            #expect(result(request, reply) == reply + "\n\n" + draft)
        }
    }

    @Test func aReceiptCannotAuthorizeUnrelatedProseOrAnUnverifiedResult() {
        let request = "Draft an email and calculate eight times nine."
        let good = "Eight times nine is 72."
        let uncertain = "\n\nI couldn’t verify the additional answer."
        for reply in ["Eight times nine is 73.", "Thirty-six times two is 72.",
                      "Sent. " + good, good + "\nYour mail was delivered.", good + " [1]",
                      "Eight times nine is 72.\u{200B}"] {
            #expect(result(request, reply) == draft + uncertain)
        }
        let declined = "You declined the change. It didn’t run."
        #expect(result(request, good, status: declined) == declined + uncertain)
        #expect(result(request, good, field: nil) == draft + uncertain)
        for expression in ["10 divided by 0", "5 divided by 2", "999999999999999999 times 12345",
                           "two times three and send it"] {
            let answer = result("Draft an email and calculate \(expression).", expression + " is 2.")
            #expect(answer == draft + uncertain)
        }
    }
}
