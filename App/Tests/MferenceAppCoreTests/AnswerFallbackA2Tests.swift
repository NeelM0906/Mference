#if DEBUG
import Foundation
@testable import MferenceAppCore
import Testing

// Supplements 87/88. The original opt-in selects the earlier wording.
extension AnswerFallback45Tests {
    @Test(arguments: Exit.allCases, [false, true])
    func scopedA2Path(_ exit: Exit, _ claim: Bool) async throws {
        try await AnswerEvidence.$enabled.withValue(true) {
            try await AnswerEvidence.$scopedCorrection.withValue(true) {
                try await exercise(exit, claim: claim)
            }
        }
    }
}
#endif
