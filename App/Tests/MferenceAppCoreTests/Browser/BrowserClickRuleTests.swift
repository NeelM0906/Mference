@testable import MferenceAppCore
import Testing

/// Which controls may be pressed without a question.
@Suite struct BrowserClickRuleTests {
    static func page(_ address: String = "https://shop.example/kettles", title: String = "Kettles",
                     controls: [BrowserControl] = []) -> BrowserPageReading {
        BrowserPageReading(address: address, title: title, controls: controls, controlCount: controls.count, embedded: [], urgent: "", text: "",
                           startsLater: false, endsEarlier: false, isCut: false, isAtTop: true, isAtBottom: true)
    }

    static func control(_ name: String, _ kind: BrowserControl.Kind = .button, shownAs: String? = nil, isPlainLink: Bool = true) -> BrowserControl {
        BrowserControl(number: 1, kind: kind, name: name, shownAs: shownAs, isPlainLink: kind == .link ? isPlainLink : nil)
    }

    func verdict(_ control: BrowserControl, on page: BrowserPageReading = Self.page()) -> BrowserClickRule.Verdict {
        BrowserClickRule.verdict(on: control, page: page)
    }

    @Test(arguments: ["Search", "Find a table", "Filters", "Apply filters", "Show 24 results", "Sort by price: low to high", "Next", "Next page »", "2",
                      "Load more", "Increase quantity", "+", "−", "Add to cart", "Add to Basket", "Add Blue kettle to cart"])
    func theShortListIsHarmless(_ name: String) { #expect(verdict(Self.control(name)) == .harmless) }

    @Test func linksAndTabsAreHarmlessUnlessTheirWordsAreNot() {
        #expect(verdict(Self.control("Opening hours", .link)) == .harmless)
        #expect(verdict(Self.control("Dinner menu", .tab)) == .harmless)
        #expect(verdict(Self.control("Unsubscribe", .link)) == .asks(.word("unsubscribe")))
        #expect(verdict(Self.control("Delete my account", .link)) == .asks(.word("delete")))
        // A link a script answers instead of the address.
        #expect(verdict(Self.control("Opening hours", .link, isPlainLink: false)) == .asks(.unknown))
    }

    @Test(arguments: ["Send", "Post comment", "Book a table", "Confirm", "Delete", "Subscribe", "I agree", "Sign up", "SAVE", "Search and book", "Filter & delete"])
    func wordsThatCommitAsk(_ name: String) {
        guard case .asks(.word) = verdict(Self.control(name)) else { Issue.record("\(name): \(verdict(Self.control(name)))"); return }
    }

    @Test(arguments: ["", "OK", "Yes", "7:30 PM", "Weiter", "確認", "→", "Go", "Searching for a new home? We will email you every day"])
    func whatCodeCannotTellAsks(_ name: String) { #expect(verdict(Self.control(name)) == .asks(.unknown)) }

    @Test(arguments: [BrowserControl.Kind.checkbox, .switch, .radio, .menuItem, .option, .file])
    func otherKindsOfControlAsk(_ kind: BrowserControl.Kind) { #expect(verdict(Self.control("Search", kind)) == .asks(.unknown)) }

    @Test func aLabelThatHidesTheVisibleWordsAsks() {
        #expect(verdict(Self.control("Search", shownAs: "Delete all")) == .asks(.word("delete")))
        #expect(verdict(Self.control("Search", shownAs: "Go ahead")) == .asks(.mismatch))
        #expect(verdict(Self.control("Search", shownAs: "Place order")) == .personOnly)
        // Most labels only say more than the button does.
        #expect(verdict(Self.control("Search the shop", shownAs: "Search")) == .harmless)
        #expect(verdict(Self.control("Read more about kettles", .link, shownAs: "Read more")) == .harmless)
    }

    @Test(arguments: ["Place order", "Place your order", "Buy now", "Pay now", "Pay $24.00", "Pay with Visa", "Complete purchase", "Confirm and pay", "ＰＬＡＣＥ ＯＲＤＥＲ"])
    func onlyThePersonPlacesAnOrder(_ name: String) { #expect(verdict(Self.control(name)) == .personOnly) }

    @Test func everyPressAsksOnACheckoutPage() {
        let card = BrowserControl(number: 2, kind: .field, name: "Card number", secret: .card)
        let pages = [Self.page("https://shop.example/checkout/address"), Self.page(title: "Secure checkout"), Self.page("https://shop.example/pay"),
                     Self.page(controls: [card]), Self.page(controls: [Self.control("Place order")])]
        for page in pages {
            #expect(verdict(Self.control("Next"), on: page) == .asks(.checkout))
            #expect(verdict(Self.control("Opening hours", .link), on: page) == .asks(.checkout))
            #expect(verdict(Self.control("Confirm"), on: page) == .personOnly)
        }
        #expect(verdict(Self.control("Next"), on: Self.page("https://shop.example/payments-explained-blog")) == .harmless)
    }
}
