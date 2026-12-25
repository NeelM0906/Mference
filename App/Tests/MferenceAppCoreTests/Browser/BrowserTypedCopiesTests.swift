import Foundation
@testable import MferenceAppCore
import Testing
import WebKit

/// Slips and wrappers of ordinary forms: what a person typed or chose stays
/// out of a reading also when they erased a sign, when each box of a code
/// stands deep in the page, and when a list would tell by what it leaves out.
@MainActor
@Suite struct BrowserTypedCopiesTests {
    /// Leaves each text in the field, one after the other, as keys would.
    private func type(_ texts: [String], in field: String, on page: BrowserTestPage) async throws {
        for text in texts {
            try await page.asPage("const f = \(field); f.value = '\(text)'; f.dispatchEvent(new InputEvent('input', { bubbles: true, composed: true })); return 1")
        }
    }

    private func beginnings(_ text: String, from first: Int = 1) -> [String] { (first...text.count).map { String(text.prefix($0)) } }

    private func reading(_ page: BrowserTestPage) async throws -> String { try await BrowserPageReader().read(page.webView).forModel }

    // MARK: A list with a gap

    nonisolated static let years = (0..<6).map { String(Calendar.current.component(.year, from: .now) + $0) }

    /// Each list with one of `years` chosen in it.
    nonisolated static let lists: [(String, @Sendable (Int) -> String)] = [
        ("menu for a card's expiry", { chosen in "<label>Expiry year <select>\(options(chosen))</select></label>" }),
        ("menus under a heading", { chosen in
            "<fieldset><legend>Expiration date</legend><label>Month <select>\((1...12).map { "<option\($0 == 3 ? " selected" : "")>\($0)</option>" }.joined())</select></label><label>Year <select>\(options(chosen))</select></label></fieldset>"
        }),
        ("menu on a page with a card", { chosen in "<label>Card number <input></label><select aria-label='Year'>\(options(chosen))</select>" }),
        ("open list the page draws", { chosen in
            "<p>Card number</p><button aria-haspopup='listbox' aria-label='Expiry year'>\(years[chosen])</button><div role='listbox'>\(years.map { "<div role='option' tabindex='0'>\($0)</div>" }.joined())</div>"
        }),
        ("open list of choices alone", { chosen in
            "<div role='combobox' tabindex='0' aria-label='Expiry year'>\(years[chosen])</div><ul>\(years.map { "<li role='option' tabindex='0'>\($0)</li>" }.joined())</ul>"
        }),
        ("open list of rows to press", { chosen in
            "<div role='combobox' tabindex='0' aria-label='Expiry year'>\(years[chosen])</div><ul>\(years.map { "<li style='cursor:pointer'>\($0)</li>" }.joined())</ul>"
        }),
        ("open list at the end of the page", { chosen in
            "<span role='combobox' tabindex='0' aria-label='Expiry year'>\(years[chosen])</span><footer>Secure shopping</footer><ul role='presentation'>\(years.map { "<li><div role='option' tabindex='-1'>\($0)</div></li>" }.joined())</ul>"
        }),
        ("open list of links with a tick", { chosen in
            "<div role='combobox' tabindex='0' aria-label='Expiry year'>\(years[chosen])</div><ul>\(years.map { "<li><a href='#y'>\($0)</a></li>" }.joined())</ul>"
        }),
        ("years in one line", { chosen in
            "<div role='combobox' tabindex='0' aria-label='Expiry year'>\(years[chosen])</div><p>\(years.joined(separator: " "))</p>"
        }),
        ("open list without a role", { chosen in
            "<p>Card number</p><button aria-haspopup='listbox' aria-label='Expiry year'>\(years[chosen])</button><div style='display:grid'>\(years.map { "<div>\($0)</div>" }.joined())</div>"
        }),
    ]
    nonisolated static func options(_ chosen: Int) -> String { years.enumerated().map { "<option\($0 == chosen ? " selected" : "")>\($1)</option>" }.joined() }

    /// The one that is missing is the one that was chosen, so a reading must
    /// be the same whatever that is.
    @Test(arguments: lists.indices) func aListIsReadTheSameWhateverIsChosen(_ index: Int) async throws {
        let (what, html) = Self.lists[index]
        var seen: Set<String> = []
        for chosen in [1, 3, 5] {
            // The markers of the fenced text are new each time.
            seen.insert(try await reading(try await BrowserTestPage.showing(html(chosen))).replacing(/(?m)^<<<.*$/, with: ""))
        }
        #expect(seen.count == 1, "\(what): \(seen.sorted().joined(separator: "\n---\n"))")
    }

    /// A typed text that is also one of a menu's choices.
    @Test func aMenuDoesNotShowWhatIsMissingFromIt() async throws {
        let menu = "<label>Batch <select><option>1000</option><option>8842</option><option>9000</option></select></label>"
        let typed = try await BrowserTestPage.showing("<label>PIN <input value='8842'></label>\(menu)"), plain = try await BrowserTestPage.showing(menu)
        #expect(try await BrowserPageReader().read(typed.webView).controls.last?.choices == nil)
        #expect(try await BrowserPageReader().read(plain.webView).controls.last?.choices == ["1000", "8842", "9000"])
    }

    /// Only a series says what is missing from it. Suggestions for what was
    /// searched stay readable.
    @Test func oneHiddenChoiceDoesNotHideAListOfWords() async throws {
        let words = ["rtx4090", "rtx4090 laptop", "graphics cards", "power supplies"]
        let page = try await BrowserTestPage.showing("<input type='search' aria-label='Search' value='rtx4090'><div role='listbox'>\(words.map { "<div role='option' tabindex='0'>\($0)</div>" }.joined())</div>")
        let names = try await BrowserPageReader().read(page.webView).controls.filter { $0.kind == .option }.map(\.name)
        #expect(names == ["[hidden]", "[hidden] laptop", "graphics cards", "power supplies"])
    }

    // MARK: One sign too many

    /// The page takes the field away and shows what was typed.
    @Test(arguments: [("<label>Verification code <input></label>", "884213", "884213 is not right"), ("<label>Password <input type='password'></label>", "hunter2secret", "Your password is hunter2secret"),
                      ("<label>CVC <input></label>", "737", "CVC 737"), ("<label>SSN <input></label>", "987-65-4321", "SSN: 987-65-4321"), ("<label>Qwertz <input></label>", "884213", "884213 is not right")])
    func aTextThatWasTooLongForAMomentStaysHidden(_ field: String, _ value: String, _ said: String) async throws {
        for extra in 1...3 {
            let page = try await BrowserTestPage.showing("\(field)<p>Welcome back to the shop</p>")
            let tooLong = beginnings(value + String("999".prefix(extra)))
            try await type(tooLong + beginnings(value + String("999".prefix(extra)), from: value.count).dropLast().reversed(), in: "document.querySelector('input')", on: page)
            #expect(!(try await reading(page)).contains(value), "\(extra) too many, field on the page")
            try await page.asPage("document.querySelector('label').remove(); document.querySelector('p').textContent = '\(said)'; return 1")
            let text = try await reading(page)
            #expect(text.contains(said.replacingOccurrences(of: value, with: "[hidden]")), "\(extra) too many: \(text)")
        }
    }

    /// The page has sent it by itself and says so, while the person erases it.
    /// What stood for a moment was meant; what is passed while erasing was not.
    @Test(arguments: [1, 5]) func whatWasSentStaysHiddenWhileItIsErased(_ extra: Int) async throws {
        let page = try await BrowserTestPage.showing("<label>Verification code <input></label><p>884213 is not right</p>"), field = "document.querySelector('input')"
        let tooLong = "884213" + String(repeating: "3", count: extra)
        try await type(beginnings(tooLong) + beginnings(tooLong, from: 6).dropLast().reversed(), in: field, on: page)
        try await Task.sleep(for: .milliseconds(700))
        try await type(beginnings("88421").reversed() + [""], in: field, on: page)
        #expect(!(try await reading(page)).contains("884213"))
        // The next one is a new text, and the first is not forgotten.
        try await type(beginnings("555111"), in: field, on: page)
        try await page.asPage("document.querySelector('p').textContent = '884213 and 555111 are not right'; return 1")
        #expect(try await reading(page).contains("[hidden] and [hidden] are not right"))
    }

    /// The page empties the field itself, before what was left stood for long.
    @Test func aCodeThePageClearsAtOnceStaysHidden() async throws {
        let page = try await BrowserTestPage.showing("<label>Verification code <input></label><p>884213 is not right</p>")
        try await type(beginnings("8842133") + ["884213", ""], in: "document.querySelector('input')", on: page)
        #expect(try await reading(page).contains("[hidden] is not right"))
    }

    /// More filled fields than are remembered, all of them still on the page.
    @Test func whatStandsInAnyOfManyFieldsIsHidden() async throws {
        let fields = (1000..<1450).map { "<input aria-label='Item' value='part-\($0)-x'>" }.joined()
        let text = try await reading(try await BrowserTestPage.showing("<p>First part-1000-x, last part-1449-x, never typed part-2000-x</p>" + fields))
        #expect(text.contains("First [hidden], last [hidden], never typed part-2000-x"), "\(text.prefix(300))")
    }

    /// The menus of a card's expiry are gone, and the same document says what was chosen: heard as it was chosen, or as it stood when it was read.
    @Test(arguments: [true, false]) func anExpiryChosenInMenusThatAreGoneStaysHidden(_ isRead: Bool) async throws {
        let year = Self.years[3]
        func months(_ chosen: Int) -> String { (1...12).map { "<option\($0 == chosen ? " selected" : "")>\($0)</option>" }.joined() }
        let page = try await BrowserTestPage.showing("<select aria-label='Guests'><option>1</option><option selected>2</option></select><select id='m' aria-label='Month'>\(months(isRead ? 7 : 1))</select><select id='y' aria-label='Year'>\(Self.options(isRead ? 3 : 0))</select>")
        if isRead {
            _ = try await reading(page)
        } else {
            try await page.asPage("m.value = '7'; m.dispatchEvent(new Event('change', { bubbles: true })); y.value = '\(year)'; y.dispatchEvent(new Event('change', { bubbles: true })); return 1")
        }
        try await page.asPage("document.body.innerHTML = '<p>Visa ending 1111, valid until 07/\(year.suffix(2)) or 7/\(year). Delivery 8/\(year), $2.\(year.suffix(2)).</p>'; return 1")
        let text = try await reading(page)
        #expect(text.contains("valid until [hidden] or [hidden]. Delivery 8/\(year), $2.\(year.suffix(2))."), "\(text)")
    }

    /// The same for a field that takes a month and a year in one, filled in or found filled.
    @Test(arguments: [true, false]) func anExpiryFromAMonthFieldThatIsGoneStaysHidden(_ isRead: Bool) async throws {
        let page = try await BrowserTestPage.showing("<label>Valid until <input type='month' autocomplete='cc-exp'\(isRead ? " value='2031-08'" : "")></label>")
        if isRead { _ = try await reading(page) } else { try await type(["2031-08"], in: "document.querySelector('input')", on: page) }
        try await page.asPage("document.body.innerHTML = '<p>Visa ending 1111, valid until 08/31, 8/2031 or 2031-08. Delivery 9/2031.</p>'; return 1")
        let text = try await reading(page)
        #expect(text.contains("valid until [hidden], [hidden] or [hidden]. Delivery 9/2031."), "\(text)")
    }

    /// Only so much of a page is looked at. A copy at its end is not told in part, nor one from a frame that comes after thousands of hidden elements.
    @Test func whatStandsAtTheEndOfAHugePageIsHidden() async throws {
        // The copy lies across the end, or right where the last part is dropped.
        for after in [0, 380, 394, 406, 420] {
            let words = String(repeating: "z", count: after), space = String(repeating: " ", count: 399_000), text = "kettle " + String(repeating: "steam ", count: 80)
            let cut = try await BrowserTestPage.showing("<input type='password' value='hunter2secret'><p>\(space)\(String(repeating: "k ", count: (1_000 - text.count - after - (after == 0 ? 3 : 14)) / 2))\(text)hun<b>ter2secret</b> \(words)more</p>")
            let end = try await reading(cut)
            #expect(!end.contains("hun") && end.contains("kettle steam") && end.contains("its end was not read"), "\(after)")
        }

        // A code in boxes, whole or not, right before the reading stops: at the limit of letters, and at the one of elements.
        for (before, after) in [("", "<p>" + String(repeating: "steam ", count: 80_000) + "</p>"), ("", String(repeating: "<i></i>", count: 41_000)),
                                        ("<p>\(String(repeating: " ", count: 399_300))\(String(repeating: "steam ", count: 115))</p>", ""), ("<div>\(String(repeating: "<i></i>", count: 39_982))</div>", "")] {
            let boxes = "884213".map { "<p>\($0)</p>" }.joined()
            let page = try await BrowserTestPage.showing("<main><p>\(String(repeating: "Kettle. ", count: 90))</p>\(before)<label>Verification code <input value='884213'></label>\(boxes)\(after)</main>")
            let text = try await reading(page)
            #expect(text.contains("its end was not read") && text.contains("Kettle.") && !text.contains("8\n8") && !text.contains("4\n2") && !text.contains("2\n1"), "\(before.count) \(text.suffix(300))")
        }

        let frame = "<iframe srcdoc=\"<p>Sign in</p><input type='password' value='hunter2secret' style='display:none'>\"></iframe>"
        let deep = try await BrowserTestPage.showing("<p>You typed hunter2secret here</p><div style='display:none'>\(String(repeating: "<i></i>", count: 41_000))</div>" + frame)
        let text = try await reading(deep)
        #expect(text.contains("You typed [hidden] here") && text.contains("Sign in"), "\(text)")
    }

    /// A field for rich text holds its words in many pieces, and more of them than a name may have.
    @Test func theEndOfALongRichTextStaysHidden() async throws {
        let words = (1...120).map { "word\($0)x" }
        let page = try await BrowserTestPage.showing("<div contenteditable aria-label='Recovery phrase'>\(words.map { "<b>\($0)</b> " }.joined())</div><p>You wrote \(words.joined(separator: " ")) there</p>")
        let text = try await reading(page)
        #expect(text.contains("You wrote") && !text.contains("word90x") && !text.contains("word115x"), "\(text.suffix(400))")
    }

    /// Typed in a frame of the same site, or in a shadow tree, that nobody sees any more.
    @Test func whatStandsInAHiddenPartOfThePageIsHidden() async throws {
        let page = try await BrowserTestPage.showing("<p></p><iframe srcdoc=\"<label>Verification code <input></label>\"></iframe><div id='host' style='display:none'></div>")
        try await page.asPage("host.attachShadow({ mode: 'open' }).innerHTML = `<input type='password' value='kettle-boils'>`; return 1")
        try await type(beginnings("884213"), in: "document.querySelector('iframe').contentDocument.querySelector('input')", on: page)
        try await page.asPage("document.querySelector('iframe').style.display = 'none'; document.querySelector('p').textContent = 'You sent 884213 and kettle-boils to us'; return 1")
        #expect(try await reading(page).contains("You sent [hidden] and [hidden] to us"))
    }

    /// Hiding more than was typed makes pages useless.
    @Test(arguments: [("Password", "kettle-boils-in-2049", "Our kettle boils in 90 seconds"), ("Security question answer", "the red kettle", "The kettle: the best of the new red ones")])
    func erasingATextHidesNoOtherWords(_ label: String, _ typed: String, _ said: String) async throws {
        for steps in [Array(beginnings(typed).reversed()), typed.split(separator: " ").indices.reversed().map { typed.split(separator: " ")[...$0].joined(separator: " ") }] {
            let page = try await BrowserTestPage.showing("<label>\(label) <input></label><p>\(said)</p>")
            try await type(beginnings(typed) + steps + [""], in: "document.querySelector('input')", on: page)
            #expect(try await reading(page).contains(said))
        }
    }

    // MARK: A code over several boxes

    /// - Parameter wrap: a box in what the page puts around it.
    private func boxes(_ count: Int, _ wrap: (String) -> String) -> String { (0..<count).map { wrap("<input maxlength='1' class='b\($0)'>") }.joined() }

    @Test(arguments: 0...8) func aCodeInBoxesStaysHiddenHoweverDeepTheyStand(_ depth: Int) async throws {
        let open = String(repeating: "<div class='w'>", count: depth), close = String(repeating: "</div>", count: depth)
        let page = try await BrowserTestPage.showing("<main><div id='d'>\(boxes(6) { open + $0 + close })</div><p>Enter it above</p></main>")
        for (index, sign) in "884213".enumerated() { try await type([String(sign)], in: "document.querySelector('.b\(index)')", on: page) }
        try await page.asPage("document.getElementById('d').remove(); document.querySelector('p').textContent = '884213 is not right'; return 1")
        #expect(try await reading(page).contains("[hidden] is not right"), "\(depth) deep")
    }

    /// Two groups with a dash, on a page with many other fields.
    @Test func aCodeInTwoGroupsOnALongFormStaysHidden() async throws {
        let others = (0..<60).map { "<label>Field \($0) <input value='text number \($0)'></label>" }.joined()
        let page = try await BrowserTestPage.showing("<form>\(others)<div id='d'><div>\(boxes(6) { "<span><b><i><u>\($0)</u></i></b></span>" })</div></div>\(others)</form><p>Enter it above</p>")
        for (index, sign) in "884213".enumerated() { try await type([String(sign)], in: "document.querySelector('.b\(index)')", on: page) }
        try await page.asPage("document.querySelector('form').remove(); document.querySelector('p').textContent = '884213 is not right'; return 1")
        #expect(try await reading(page).contains("[hidden] is not right"))
    }

    /// Other short fields stand right before the code, or another code does.
    @Test(arguments: ["<input value='12'><input value='04'><input value='1987'><input value='CA'><input value='+1'>", String(repeating: "<input type='number' value='1'>", count: 14),
                      "<div>" + String(repeating: "<input maxlength='1' value='7'>", count: 9) + "</div><div>" + String(repeating: "<input maxlength='1' value='6'>", count: 8) + "</div>"])
    func aCodeAfterOtherShortFieldsStaysHidden(_ others: String) async throws {
        let page = try await BrowserTestPage.showing("""
            <form>\(others)<div><h3>Code</h3><div class="otp">\(boxes(6) { $0 })</div></div><div><h3>Second code</h3><div class="otp">\(boxes(6) { $0.replacingOccurrences(of: "class='b", with: "class='c") })</div></div></form><p>Enter them above</p>
            """)
        for (code, name) in [("884213", "b"), ("551234", "c")] {
            for (index, sign) in code.enumerated() { try await type([String(sign)], in: "document.querySelector('.\(name)\(index)')", on: page) }
        }
        try await page.asPage("document.querySelector('form').remove(); document.querySelector('p').textContent = '884213 or 551234 is not right'; return 1")
        #expect(try await reading(page).contains("[hidden] or [hidden] is not right"))
    }

    /// No wrapper at all: every field of the form stands in one row.
    @Test(arguments: [String(repeating: "<input type='number' value='1'>", count: 14), (0..<60).map { "<input value='text number \($0)'>" }.joined()])
    func aCodeInOneRowWithManyFieldsStaysHidden(_ others: String) async throws {
        let page = try await BrowserTestPage.showing("<form>\(others)\(boxes(6) { $0 })</form><p>Enter it above</p>")
        for (index, sign) in "884213".enumerated() { try await type([String(sign)], in: "document.querySelector('.b\(index)')", on: page) }
        try await page.asPage("document.querySelector('form').remove(); document.querySelector('p').textContent = '884213 is not right'; return 1")
        #expect(try await reading(page).contains("[hidden] is not right"))
    }

    /// Each box is a component with a shadow tree of its own, also after a long form.
    @Test(arguments: [true, false], [0, 50]) func aCodeInBoxesWithShadowTreesStaysHidden(_ isGone: Bool, _ others: Int) async throws {
        let page = try await BrowserTestPage.showing("<form>\((0..<others).map { "<input value='text number \($0)'>" }.joined())</form><div id='d'></div><p>Enter it above</p>")
        try await page.asPage("""
            for (let i = 0; i < 6; i++) { const box = document.createElement('code-box'); document.getElementById('d').append(box); box.attachShadow({ mode: 'open' }).innerHTML = '<div><input maxlength=1></div>'; }
            return 1
            """)
        for (index, sign) in "884213".enumerated() { try await type([String(sign)], in: "document.querySelectorAll('code-box')[\(index)].shadowRoot.querySelector('input')", on: page) }
        try await page.asPage("\(isGone ? "document.getElementById('d').remove();" : "") document.querySelector('p').textContent = '884213 is not right'; return 1")
        #expect(try await reading(page).contains("[hidden] is not right"))
    }

    /// Filled in before the page's scripts, or Mference, heard anything.
    @Test func aCodeThatStandsInShadowTreesFromTheStartIsHidden() async throws {
        let page = try await BrowserTestPage.showing("""
            <div>\("884213".map { "<code-box><template shadowrootmode='open'><input maxlength=1 value='\($0)'></template></code-box>" }.joined())</div><p>You typed 884213</p>
            """)
        try await page.asPage("""
            for (const box of document.querySelectorAll('code-box')) { const inside = box.querySelector('template'); if (inside && !box.shadowRoot) box.attachShadow({ mode: 'open' }).append(inside.content); }
            return 1
            """)
        #expect(try await reading(page).contains("You typed [hidden]"))
    }

    // MARK: The known limit

    /// What was typed stays in its page and goes with it (accepted by the
    /// owner, 2026-12-24). Whoever changes that should see it here.
    @Test func theNextPageKnowsOnlyCardNumbers() async throws {
        let page = try await BrowserTestPage.showing("<label>Passport number <input></label><label>Card number <input id='c'></label>")
        try await type(["X1234567"], in: "document.querySelector('input')", on: page)
        try await type(["4242424242424242"], in: "document.getElementById('c')", on: page)
        try await page.show("<h1>Check your answers</h1><p>Passport number X1234567</p><p>Card 4242 4242 4242 4242</p>")
        let text = try await reading(page)
        #expect(text.contains("Passport number X1234567") && text.contains("Card [hidden]"))
    }
}
