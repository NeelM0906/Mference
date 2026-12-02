import Foundation
import MferenceAppCore
@testable import MferenceAppUI
import Testing

/// The "Thinking…" chip opens only when there is something to show.
@Suite struct StepsDisclosureTests {
    @Test func opensOnlyWithReasoningOrSteps() {
        #expect(!StepsDisclosure.hasDetails(steps: [], reasoning: nil))
        #expect(!StepsDisclosure.hasDetails(steps: [], reasoning: ""))
        #expect(!StepsDisclosure.hasDetails(steps: [], reasoning: "\n\n"))
        #expect(StepsDisclosure.hasDetails(steps: [], reasoning: "The person wants a short answer."))
        #expect(StepsDisclosure.hasDetails(steps: [.search("weather lisbon", results: 3)], reasoning: nil))
    }
}

/// The chip over an answer appears only when a model reasons or used tools.
@Suite struct DisclosureTitleTests {
    @Test func noChipWhileANonReasoningModelReadsThePrompt() {
        let waiting = ChatMessageItem(role: .assistant, content: "", model: .quick, isStreaming: true)
        #expect(waiting.disclosureTitle == nil)
    }

    @Test func thinkingWhileReasoningStreamsThenReasoning() {
        var item = ChatMessageItem(role: .assistant, content: "", reasoning: "Let me check.",
                                   model: .deep, isStreaming: true)
        #expect(item.disclosureTitle == "Thinking…")
        item.content = "Paris."
        #expect(item.disclosureTitle == "Reasoning")
        item.isStreaming = false
        #expect(item.disclosureTitle == "Reasoning")
    }

    @Test func stepsKeepTheirTitleWhileStreaming() {
        let item = ChatMessageItem(role: .assistant, content: "", steps: [.search("weather lisbon", results: 3)],
                                   model: .quick, isStreaming: true)
        #expect(item.disclosureTitle == "Searched the web · 1 search")
    }
}

/// The About panel links the website.
@Suite struct AboutPanelTests {
    @Test func creditsLinkTheWebsite() {
        let credits = AboutPanel.credits()
        #expect(credits.string.contains("neelm0906.github.io/Mference/"))
        let range = (credits.string as NSString).range(of: AboutPanel.websiteLabel)
        let link = credits.attribute(.link, at: range.location, effectiveRange: nil) as? URL
        #expect(link == MferenceLinks.website)
    }
}
