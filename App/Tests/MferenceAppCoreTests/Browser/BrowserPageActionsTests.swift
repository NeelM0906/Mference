import AppKit
import Foundation
@testable import MferenceAppCore
import Testing
import WebKit

/// Actions on real pages in WebKit. What the page heard is read from the page.
@MainActor
@Suite struct BrowserPageActionsTests {
    /// Reads the page, then acts on the control called `name`.
    func act(on name: String, of page: BrowserTestPage, _ action: (Int) -> BrowserAction) async throws -> BrowserActionOutcome {
        let reading = try await BrowserPageReader().read(page.webView)
        let control = try #require(reading.controls.first { $0.name == name }, "no control \(name)")
        return try await BrowserPageActions.run(action(control.number), in: page.webView)
    }

    /// A page that writes down every event it hears.
    static let listening = """
    <script>window.heard = []; for (const type of ['pointerdown','mousedown','pointerup','mouseup','click','keydown','beforeinput','input','keyup','change','submit'])
    document.addEventListener(type, e => { heard.push(type); if (type === 'submit') e.preventDefault(); }, true);</script>
    """

    func heard(_ page: BrowserTestPage) async throws -> [String] { try await page.asPage("return window.heard") as? [String] ?? [] }

    @Test func aClickIsTheWholePointerSequence() async throws {
        let page = try await BrowserTestPage.showing("\(Self.listening)<button onclick=\"document.title = 'pressed'\">Go</button>")
        #expect(try await act(on: "Go", of: page) { .click($0) }.result == .done)
        #expect(try await heard(page) == ["pointerdown", "mousedown", "pointerup", "mouseup", "click"])
        #expect(try await page.asPage("return document.title") as? String == "pressed")
    }

    /// As React's and most menu libraries' lists do.
    @Test func aMenuThatOpensOnPointerDownOpens() async throws {
        let page = try await BrowserTestPage.showing("""
        <button aria-expanded="false" id="size">Size</button><ul id="list" hidden><li role="option">Medium</li></ul>
        <script>size.addEventListener('pointerdown', () => { list.hidden = false; size.setAttribute('aria-expanded', 'true'); });
        list.firstChild.addEventListener('mouseup', e => { size.textContent = e.target.textContent; });</script>
        """)
        #expect(try await act(on: "Size", of: page) { .click($0) }.result == .done)
        #expect(try await act(on: "Medium", of: page) { .click($0) }.result == .done)
        #expect(try await page.asPage("return size.textContent") as? String == "Medium")
    }

    // MARK: Typing

    @Test func typingReplacesWhatAFieldHoldsAndTellsThePage() async throws {
        let page = try await BrowserTestPage.showing("\(Self.listening)<form><label>Name <input value='Bob'></label><label>Wishes <textarea></textarea></label></form>")
        let outcome = try await act(on: "Name", of: page) { .type($0, "Ada Lovelace") }
        #expect(outcome == BrowserActionOutcome(result: .done, value: "Ada Lovelace"))
        #expect(try await heard(page) == ["keydown", "beforeinput", "input", "keyup", "change"])
        #expect(try await act(on: "Wishes", of: page) { .type($0, "No nuts") }.result == .done)
        #expect(try await act(on: "Name", of: page) { .type($0, "") }.result == .done)
        #expect(try await page.asPage("return [...document.forms[0].elements].map(e => e.value).join('|')") as? String == "|No nuts")
        #expect(try await act(on: "Wishes", of: page) { .type($0, "No nuts") }.result == .unchanged)
    }

    /// React keeps its own copy of a field's value and ignores an input event
    /// that does not change it. This is that check, without React.
    @Test func aFieldThatTracksItsOwnValueHearsTheChange() async throws {
        let page = try await BrowserTestPage.showing("""
        <input id="field" aria-label="City"><script>
        const own = Object.getOwnPropertyDescriptor(HTMLInputElement.prototype, 'value'); let tracked = '';
        Object.defineProperty(field, 'value', { get() { return own.get.call(this); }, set(v) { tracked = v; own.set.call(this, v); } });
        window.state = ''; document.addEventListener('input', () => { const now = own.get.call(field); if (now !== tracked) { tracked = now; state = now; } });
        </script>
        """)
        #expect(try await act(on: "City", of: page) { .type($0, "Oslo") }.result == .done)
        #expect(try await page.asPage("return state") as? String == "Oslo")
    }

    @Test func aFieldThatPutsItsValueBackSaysSo() async throws {
        let page = try await BrowserTestPage.showing("""
        <input id="a" aria-label="Fixed" value="old"><input id="b" aria-label="Phone"><script>
        a.addEventListener('input', () => { a.value = 'old'; }); b.addEventListener('input', () => { b.value = '07700 900123'; });</script>
        """)
        #expect(try await act(on: "Fixed", of: page) { .type($0, "new") } == BrowserActionOutcome(result: .notTaken))
        #expect(try await act(on: "Phone", of: page) { .type($0, "07700900123") } == BrowserActionOutcome(result: .done), "the page wrote it its own way")
    }

    @Test func richTextFieldsTakeText() async throws {
        let page = try await BrowserTestPage.showing(#"<div contenteditable="true" role="textbox" aria-label="Message">old words</div>"#)
        #expect(try await act(on: "Message", of: page) { .type($0, "Hello there") }.result == .done)
        #expect(try await page.asPage("return document.querySelector('div').textContent") as? String == "Hello there")
    }

    /// Whatever is typed, nothing is sent: no key ever is Return, and no text
    /// holds a line break.
    @Test func typingNeverSubmits() async throws {
        let page = try await BrowserTestPage.showing("\(Self.listening)<form><input aria-label='Search'><button>Go</button></form>")
        #expect(try await act(on: "Search", of: page) { .type($0, "kettles Enter") }.result == .done)
        #expect(try await !heard(page).contains("submit"))
        for text in ["a\nb", "a\r\nb", "a\u{2028}b", "a\tb", "a\u{85}b", "\u{1B}"] {
            #expect(try await act(on: "Search", of: page) { .type($0, text) }.result == .notOneLine, "\(text.debugDescription)")
        }
        let kept = "héllo, wörld 👋🏽 \"quoted\""
        #expect(try await act(on: "Search", of: page) { .type($0, kept) } == BrowserActionOutcome(result: .done, value: kept))
        #expect(try await !heard(page).contains("submit"))
    }

    @Test func onlyThePersonEntersSecrets() async throws {
        let page = try await BrowserTestPage.showing("""
        \(Self.listening)<input type="password" aria-label="Password"><input aria-label="Card number"><input autocomplete="one-time-code" aria-label="Digits">
        <input aria-label="Passport number"><input aria-label="Notes"><select aria-label="Expiry month"><option>01</option><option>02</option></select>
        """)
        let secrets: [(String, BrowserControl.Secret)] = [("Password", .password), ("Card number", .card), ("Digits", .code), ("Passport number", .identity)]
        for (name, secret) in secrets {
            #expect(try await act(on: name, of: page) { .type($0, "1234") } == BrowserActionOutcome(result: .needsPerson, secret: secret))
        }
        for card in ["it is 4242 4242 4242 4242", "4242.4242.4242.4242", "4242/4242/4242/4242", "4242  4242\u{A0}4242\u{2011}4242", "4242\u{200B}424242424242"] {
            #expect(try await act(on: "Notes", of: page) { .type($0, card) } == BrowserActionOutcome(result: .needsPerson, secret: .card), "\(card)")
        }
        #expect(try await act(on: "Expiry month", of: page) { .choose($0, "02") }.result == .needsPerson)
        // Right after words that ask for a code: what could be one is the person's, other words are not.
        let asking = try await BrowserTestPage.showing("<p>We sent you a code</p><label>Enter it here <input></label>")
        for code in ["884213", "ab12-cd34", "WDJB-MJHT", "884 213"] {
            #expect(try await act(on: "Enter it here", of: asking) { .type($0, code) } == BrowserActionOutcome(result: .needsPerson, secret: .code), "\(code)")
        }
        #expect(try await act(on: "Enter it here", of: asking) { .type($0, "kettle") }.result == .done)
        #expect(try await heard(page).isEmpty)
        #expect(try await page.asPage("return [...document.querySelectorAll('input')].map(e => e.value).join('')") as? String == "")
    }

    @Test func textAFieldCannotHoldIsRefusedAndLeavesItAsItWas() async throws {
        let page = try await BrowserTestPage.showing("""
        <input type="date" aria-label="Day" value="2027-01-30"><input type="number" aria-label="Guests" value="2"><input maxlength="5" aria-label="Postcode">
        <input readonly aria-label="Total" value="$10"><button>Go</button>
        """)
        #expect(try await act(on: "Day", of: page) { .type($0, "tomorrow") } == BrowserActionOutcome(result: .wrongFormat, type: "date"))
        #expect(try await act(on: "Guests", of: page) { .type($0, "two") } == BrowserActionOutcome(result: .wrongFormat, type: "number"))
        #expect(try await act(on: "Postcode", of: page) { .type($0, "SW1A 1AA") } == BrowserActionOutcome(result: .tooLong, limit: 5))
        #expect(try await act(on: "Total", of: page) { .type($0, "$1") }.result == .disabled)
        #expect(try await act(on: "Go", of: page) { .type($0, "x") }.result == .notAField)
        #expect(try await page.asPage("return [...document.querySelectorAll('input')].map(e => e.value).join('|')") as? String == "2027-01-30|2||$10")
        #expect(try await act(on: "Day", of: page) { .type($0, "2027-01-31") }.result == .done)
    }

    // MARK: Menus, scrolling and stale numbers

    @Test func aMenuTakesOneOfItsOwnChoices() async throws {
        let page = try await BrowserTestPage.showing("""
        \(Self.listening)<select aria-label="Size"><option>Small</option><option>Medium</option><option>Large</option><option>Extra large</option><option disabled>Huge</option></select>
        """)
        #expect(try await act(on: "Size", of: page) { .choose($0, "medium") } == BrowserActionOutcome(result: .done, value: "Medium"))
        #expect(try await heard(page) == ["input", "change"])
        #expect(try await act(on: "Size", of: page) { .choose($0, "Medium") }.result == .unchanged)
        // "large" is a choice of its own, "extra" fits only one, "l" fits several.
        #expect(try await act(on: "Size", of: page) { .choose($0, "large") }.value == "Large")
        #expect(try await act(on: "Size", of: page) { .choose($0, "extra") }.value == "Extra large")
        let none = try await act(on: "Size", of: page) { .choose($0, "Huge") }
        #expect(none == BrowserActionOutcome(result: .noSuchChoice, choices: ["Small", "Medium", "Large", "Extra large"]))
        #expect(try await act(on: "Size", of: page) { .choose($0, "l") }.result == .noSuchChoice)
    }

    /// As in a reading: a list with a gap in it would tell what was typed.
    @Test func aListWithSomethingToHideIsNotTold() async throws {
        let page = try await BrowserTestPage.showing("<label>PIN <input value='8842'></label><label>Batch <select><option>1000</option><option>8842</option></select></label>")
        #expect(try await act(on: "Batch", of: page) { .choose($0, "Huge") } == BrowserActionOutcome(result: .noSuchChoice))
    }

    @Test func scrollingMovesThePageOrItsInnerPart() async throws {
        let page = try await BrowserTestPage.showing("<div style='height:3000px'>Long</div>")
        #expect(try await BrowserPageActions.run(.scroll(.down), in: page.webView).result == .done)
        #expect(try await page.asPage("return scrollY") as? Double == 680)
        #expect(try await BrowserPageActions.run(.scroll(.up), in: page.webView).result == .done)
        #expect(try await BrowserPageActions.run(.scroll(.up), in: page.webView).result == .unchanged)

        try await page.show("<div id='inner' style='height:600px;overflow:auto'><div style='height:3000px'>Long</div></div>")
        #expect(try await BrowserPageActions.run(.scroll(.down), in: page.webView).result == .done)
        #expect(try await page.asPage("return inner.scrollTop") as? Double == 510)
    }

    @Test func aNumberOfAControlThatIsGoneDoesNothing() async throws {
        let page = try await BrowserTestPage.showing("\(Self.listening)<button>Old</button><button disabled>Off</button>")
        let old = try await BrowserPageReader().read(page.webView).controls[0].number
        #expect(try await act(on: "Off", of: page) { .click($0) }.result == .disabled)
        try await page.asPage("document.querySelector('button').replaceWith(Object.assign(document.createElement('button'), { textContent: 'New' }))")
        #expect(try await BrowserPageActions.run(.click(old), in: page.webView).result == .gone)
        #expect(try await BrowserPageActions.run(.click(9_999), in: page.webView).result == .gone)
        #expect(try await heard(page).isEmpty)
    }

    @Test func whatIsNoLongerShownCannotBePressed() async throws {
        let page = try await BrowserTestPage.showing("\(Self.listening)<button>Delete</button><label><input type='checkbox' style='opacity:0'>Gift wrap</label>")
        let numbers = try await BrowserPageReader().read(page.webView).controls.map(\.number)
        #expect(try await BrowserPageActions.run(.click(numbers[1]), in: page.webView).result == .done, "a drawn box is pressed through its hidden one")
        for style in ["display:none", "visibility:hidden", "opacity:0"] {
            try await page.asPage("heard.length = 0; document.querySelector('button').style.cssText = '\(style)'")
            #expect(try await BrowserPageActions.run(.click(numbers[0]), in: page.webView).result == .gone, "\(style)")
            #expect(try await heard(page).isEmpty)
        }
    }

    /// Read, then moved, clipped or covered: a person could not press it either.
    @Test func whatIsOutOfReachCannotBePressed() async throws {
        let html = "\(Self.listening)<div id='place'><button>Pay later</button><label><input type='checkbox'>Add insurance</label></div><dialog>Wait</dialog>"
        for change in ["place.style.transform = 'translateX(-3000px)'", "place.style.cssText = 'height:0;overflow:hidden'", "place.inert = true",
                       "place.hidden = true", "document.querySelector('dialog').showModal()"] {
            let page = try await BrowserTestPage.showing(html)
            let numbers = try await BrowserPageReader().read(page.webView).controls.map(\.number)
            try await page.asPage(change)
            for number in numbers {
                let result = try await BrowserPageActions.run(.click(number), in: page.webView).result
                #expect(result == .covered || result == .gone, "\(change)")
            }
            #expect(try await page.asPage("return document.querySelector('input').checked") as? Bool == false, "\(change)")
            #expect(try await heard(page).isEmpty, "\(change)")
        }
    }

    @Test func aControlWithoutABoxOfItsOwnCanBePressed() async throws {
        let page = try await BrowserTestPage.showing("\(Self.listening)<button style='display:contents'><span>Open</span></button>")
        #expect(try await act(on: "Open", of: page) { .click($0) }.result == .done)
        #expect(try await heard(page).contains("click"))
    }

    /// A reading tells nothing a field holds but Mference's own words, and
    /// those only until somebody changes them.
    @Test func whatMferenceTypedIsToldAtTheNextReading() async throws {
        let page = try await BrowserTestPage.showing("""
        <input aria-label="City"><div contenteditable="true" aria-label="Note"></div><select aria-label="Size"><option>Small</option><option>Large</option></select>
        <iframe width="300" height="100" srcdoc="<input aria-label='Inside'>"></iframe>
        """)
        let reader = BrowserPageReader()
        let numbers = try await reader.read(page.webView).controls.map(\.number)
        try #require(numbers.count == 4)
        for (number, text) in zip([numbers[0], numbers[1], numbers[3]], ["Oslo 2", "Table 12", "iphone15"]) {
            #expect(try await BrowserPageActions.run(.type(number, text), in: page.webView) == BrowserActionOutcome(result: .done, value: text))
        }
        #expect(try await BrowserPageActions.run(.choose(numbers[2], "Large"), in: page.webView).value == "Large")
        try await page.asPage("document.body.append('Hotels in Oslo 2, iphone15')")
        let after = try await reader.read(page.webView)
        #expect(after.controls.map(\.value) == ["Oslo 2", "Table 12", "Large", "iphone15"])
        #expect(after.text.contains("Hotels in Oslo 2, iphone15"))
        try await page.asPage("document.querySelector('input').value = 'Oslo 2 '; document.querySelector('[contenteditable]').textContent = 'Table 123'")
        #expect(try await reader.read(page.webView).controls.map(\.value) == ["Oslo 2", nil, "Large", "iphone15"])
    }

    /// A page of results shows the searched words in a field of its own.
    @Test func whatMferenceTypedOnAnotherPageStaysReadable() async throws {
        let results = "<input type='search' value='iphone15'><p>24 results for iphone15</p>"
        let page = try await BrowserTestPage.showing(results), reader = BrowserPageReader()
        #expect(try await reader.read(page.webView).text == "24 results for [hidden]")
        reader.ownWords = ["iphone15"]
        let reading = try await reader.read(page.webView)
        #expect(reading.text == "24 results for iphone15")
        #expect(reading.controls.first?.value == nil, "who typed it there is not known")
        try await page.show("<input type='password' value='iphone15'><p>iphone15</p>")
        #expect(try await reader.read(page.webView).text == "[hidden]")
    }

    /// A page can turn any field into a password field while it is filled in.
    @Test func aFieldThatBecomesAPasswordFieldIsLeftToThePerson() async throws {
        let page = try await BrowserTestPage.showing("<input aria-label='Nickname' onkeydown=\"this.type = 'password'\">")
        #expect(try await act(on: "Nickname", of: page) { .type($0, "ada") } == BrowserActionOutcome(result: .needsPerson, secret: .password))
        #expect(try await page.asPage("return document.querySelector('input').value") as? String == "")
    }

    /// A page that copies a password into another field, from a place only
    /// the reader looked at, and half an emoji: neither reaches the answer.
    @Test func anAnswerHoldsNoSecretAndIsAlwaysText() async throws {
        let page = try await BrowserTestPage.showing("""
        <div id="host"></div><input id="name" aria-label="Name"><input id="short" aria-label="Short"><script>
        host.attachShadow({ mode: 'open' }).innerHTML = '<input type="password" aria-label="Password" value="hunter2secret">';
        document.getElementById('name').addEventListener('input', e => { e.target.value = 'user / hunter2secret'; });
        document.getElementById('short').addEventListener('input', e => { e.target.value = e.target.value.slice(0, 3); });</script>
        """)
        #expect(try await act(on: "Name", of: page) { .type($0, "Ada") } == BrowserActionOutcome(result: .done))
        #expect(try await act(on: "Short", of: page) { .type($0, "ab👋") } == BrowserActionOutcome(result: .done))
    }

    /// The reading says only that a field with no name is filled in. A page
    /// that puts the old text back must not make typing tell more.
    @Test func whatStoodInAFieldThatWasHeldBackIsNotTold() async throws {
        let page = try await BrowserTestPage.showing("<input value='hunter2secret'><script>const f = document.querySelector('input'); f.addEventListener('input', () => { f.value = 'hunter2secret'; });</script>")
        let reading = try await BrowserPageReader().read(page.webView)
        #expect(reading.controls.first?.value == nil)
        let outcome = try await BrowserPageActions.run(.type(reading.controls[0].number, "new"), in: page.webView)
        #expect(outcome == BrowserActionOutcome(result: .notTaken))
    }

    // MARK: The app's own shortcuts

    /// The bug seen in another app: letters typed into a page opened that
    /// app's menus. Here every letter, digit and sign is a menu command, with
    /// and without Command, and the page has the window's focus.
    @Test func nothingTypedReachesAMenuCommandOfTheApp() async throws {
        // The queue of the app is left alone: taking events from it ends the test process.
        let keys = (33...126).map { String(UnicodeScalar($0)!) }
        let counter = MenuCounter(), menu = NSMenu(), sub = NSMenu()
        for key in keys {
            for modifiers in [NSEvent.ModifierFlags(), .command, [.command, .shift]] {
                let item = NSMenuItem(title: key, action: #selector(MenuCounter.pressed), keyEquivalent: key)
                (item.keyEquivalentModifierMask, item.target) = (modifiers, counter)
                sub.addItem(item)
            }
        }
        menu.addItem(withTitle: "All", action: nil, keyEquivalent: "").submenu = sub
        let page = try await BrowserTestPage.showing("\(Self.listening)<input aria-label='Everything'><button>Go</button>")
        let app = NSApplication.shared, menuBefore = app.mainMenu
        let window = NSWindow(contentRect: CGRect(x: 0, y: 0, width: 400, height: 300), styleMask: [.titled], backing: .buffered, defer: false)
        window.isReleasedWhenClosed = false
        window.contentView = page.webView
        window.makeFirstResponder(page.webView)
        app.mainMenu = menu
        let monitor = NSEvent.addLocalMonitorForEvents(matching: [.keyDown, .keyUp, .flagsChanged]) { event in
            counter.keyPresses += 1
            return event
        }
        defer {
            monitor.map(NSEvent.removeMonitor)
            window.contentView = nil
            window.close()
            app.mainMenu = menuBefore
        }
        for key in keys { #expect(try await act(on: "Everything", of: page) { .type($0, key) }.result == .done) }
        #expect(try await act(on: "Everything", of: page) { .type($0, keys.joined()) }.result == .done)
        #expect(try await act(on: "Go", of: page) { .click($0) }.result == .done)
        #expect(try await heard(page).filter { $0 == "keydown" }.count == keys.count + 1, "the page did hear them")
        #expect(counter.keyPresses == 0)
        #expect(counter.commands == 0)
        // The same way in does press a menu command, so the zeros mean something.
        let press = try #require(NSEvent.keyEvent(with: .keyDown, location: .zero, modifierFlags: .command, timestamp: 0, windowNumber: 0, context: nil,
                                                  characters: "k", charactersIgnoringModifiers: "k", isARepeat: false, keyCode: 40))
        app.sendEvent(press)
        #expect(counter.keyPresses == 1)
        #expect(counter.commands == 1)
    }

    /// The other half of the rule above, for events that would only be queued:
    /// nothing in the browser can make one, or use Accessibility.
    @Test func theBrowserHasNoWayToMakeAnEventOfTheApp() throws {
        let folder = URL(filePath: #filePath).deletingLastPathComponent().appending(path: "../../../Sources/MferenceAppCore/Browser").standardized
        let files = try FileManager.default.contentsOfDirectory(at: folder, includingPropertiesForKeys: nil).filter { $0.pathExtension == "swift" }
        #expect(files.count >= 7)
        for file in files {
            var source = try String(contentsOf: file, encoding: .utf8)
            // WebKit receives these events from AppKit. Scan the entire method bodies,
            // including anything on the same line as the incoming event parameter.
            if file.lastPathComponent == "BrowserErrand.swift" {
                for method in ["mouseDown", "keyDown", "mouseMoved", "mouseEntered"] {
                    source = source.replacing("override func \(method)(with event: NSEvent)", with: "")
                }
            }
            let code = source.split(separator: "\n").filter { !$0.trimmingPrefix(while: \.isWhitespace).hasPrefix("//") }
            for name in ["NSEvent", "CGEvent", "AXUIElement", "postEvent", "sendEvent", "keyEvent(", "mouseEvent(", "otherEvent(", "osascript", "NSAppleScript"] {
                #expect(!code.contains { $0.contains(name) }, "\(file.lastPathComponent) uses \(name)")
            }
        }
    }
}

@MainActor
private final class MenuCounter: NSObject {
    var commands = 0, keyPresses = 0
    @objc func pressed() { commands += 1 }
}
