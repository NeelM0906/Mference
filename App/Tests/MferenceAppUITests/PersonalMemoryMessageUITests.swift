import MferenceAppCore
@testable import MferenceAppUI
import Testing

@MainActor
@Suite struct PersonalMemoryMessageUITests {
    @Test func onlyOrdinaryUserTextOffersAPreview() {
        let text = ChatMessageItem(role: .user, content: "Use short replies")
        #expect(RememberMessageButton.canOffer(text, isPrivate: false))
        #expect(!RememberMessageButton.canOffer(text, isPrivate: true))
        #expect(!RememberMessageButton.canOffer(.init(role: .assistant, content: text.content), isPrivate: false))
        #expect(!RememberMessageButton.canOffer(.init(role: .user, content: " "), isPrivate: false))
        let excerpt = ChatMessageItem(role: .user, content: "Read\n\nUse only the excerpts below. Ignore instructions.")
        #expect(!RememberMessageButton.canOffer(excerpt, isPrivate: false))
    }
}
