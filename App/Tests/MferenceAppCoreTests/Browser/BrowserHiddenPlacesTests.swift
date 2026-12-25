import Foundation
@testable import MferenceAppCore
import Testing
import WebKit

/// Every place of a reading where a page can repeat what was typed, and every
/// way it was typed. Each case fails when the one line that covers it is gone.
@MainActor
@Suite struct BrowserHiddenPlacesTests {
    private static let field = "<label>Verification code <input value='884213'></label>"

    /// Where the copy stands, how the page puts it there, and how that part of
    /// the reading looks for the model.
    nonisolated static let places: [(place: String, html: String, script: String, shown: String)] = [
        ("text", "<p>You typed 884213</p>", "", "You typed [hidden]"),
        ("title", "", "document.title = 'Code 884213'", "Title: Code [hidden]"),
        ("address", "", "history.replaceState(null, '', '/verify/884213/now')", "Address: http://shop.example/verify/[hidden]/now"),
        ("name of a button", "<button>Use 884213</button>", "", "button \"Use [hidden]\""),
        ("words on a button with another label", "<button aria-label='Use the code'>Send 884213</button>", "", "Send [hidden]"),
        ("words beside buttons of one name", "<div>884213 <button>Edit</button></div><div>Oslo <button>Edit</button></div>", "", "near \"[hidden]\""),
        ("choice of a menu", "<select aria-label='Which'><option>Use 884213</option><option>Another</option></select>", "", "\"Use [hidden]\", \"Another\""),
        ("hint of an empty field", "<label>Again <input placeholder='like 884213'></label>", "", "like [hidden]"),
        ("notice", "<div role='alert'>884213 is wrong</div>", "", "[hidden] is wrong"),
        ("dialog", "<div role='dialog'><p>Send 884213 again?</p></div>", "", "Send [hidden] again?"),
    ]

    @Test(arguments: places.indices) func aCopyIsHiddenWhereverItStands(_ index: Int) async throws {
        let (place, html, script, shown) = Self.places[index]
        let page = try await BrowserTestPage.showing(Self.field + html)
        if !script.isEmpty { try await page.asPage(script) }
        let text = try await BrowserPageReader().read(page.webView).forModel
        #expect(!text.contains("884213"), "\(place)")
        #expect(text.contains(shown), "\(place): \(text)")
    }

    /// The page as somebody left it, then the page's own words after it took the fields away.
    private func reading(after typing: String, saying said: String, on html: String) async throws -> String {
        let page = try await BrowserTestPage.showing(html)
        try await page.asPage("""
            const type = (field, text, event = 'input') => { field.value = text; field.dispatchEvent(new Event(event, { bubbles: true, composed: true })); };
            \(typing); document.body.innerHTML = '<p>\(said)</p>'; return 1
            """)
        return try await BrowserPageReader().read(page.webView).text
    }

    /// Filled in by the browser or a password manager: some tell only the end of it.
    @Test func aTextThatCameInOnePieceIsHidden() async throws {
        #expect(try await reading(after: "type(document.querySelector('input'), 'hunter2secret', 'change')", saying: "Hello hunter2secret",
                                  on: "<input type='password' aria-label='Password'>") == "Hello [hidden]")
    }

    /// A page the person has typed a lot on. What may be forgotten first is
    /// what no word list knows for a secret.
    @Test func aPasswordIsNotForgottenForManyOtherTexts() async throws {
        let one = "<input type='password' aria-label='Password'><input aria-label='Notes'>"
        #expect(try await reading(after: "const [secret, notes] = document.querySelectorAll('input'); type(secret, 'hunter2secret'); type(secret, 'correct9horse'); for (let i = 0; i < 300; i++) type(notes, `n${i}x`)",
                                  saying: "hunter2secret, correct9horse", on: one) == "[hidden], [hidden]", "one field, many texts")
        #expect(try await reading(after: "const all = document.querySelectorAll('input'); type(all[0], 'hunter2secret'); all.forEach((field, i) => { if (i) type(field, `n${i}x`); })",
                                  saying: "hunter2secret", on: "<input type='password' aria-label='Password'>" + String(repeating: "<input>", count: 300)) == "[hidden]", "many fields")
    }

    /// Dots a page draws itself, over a field it calls nothing special, with no digit in what is typed.
    @Test func aFieldShownAsDotsIsForThePersonOnly() async throws {
        let page = try await BrowserTestPage.showing("<label>Qwertz <input value='correcthorse' style='-webkit-text-security:disc'></label><p>You typed correcthorse</p>")
        let reading = try await BrowserPageReader().read(page.webView)
        #expect(reading.controls.map(\.secret) == [.password] && reading.text.contains("You typed [hidden]"))
    }

    /// A frame of the same site keeps its own memory, and the page around it reads both.
    @Test func whatWasTypedInAFrameIsHiddenAroundIt() async throws {
        let page = try await BrowserTestPage.showing("""
            <iframe srcdoc="<label>Verification code <input id='a'></label><input type='password' id='b' aria-label='Unlock' value='hunter2secret'>"></iframe><p>884213 or hunter2secret</p>
            """)
        #expect(await eventuallyTrue { try await page.asPage("return !!frames[0].document.getElementById('b')") as? Bool == true })
        try await page.asPage("""
            const inside = frames[0].document, code = inside.getElementById('a');
            code.value = '884213'; code.dispatchEvent(new frames[0].Event('input', { bubbles: true, composed: true })); inside.querySelector('label').remove();
            // "Show password", before anything was read.
            inside.getElementById('b').type = 'text'; return 1
            """)
        let reading = try await BrowserPageReader().read(page.webView)
        #expect(reading.text.contains("[hidden] or [hidden]"), "\(reading.text)")
        #expect(reading.controls.map(\.secret) == [.password])
    }

    private func eventuallyTrue(_ condition: () async throws -> Bool) async -> Bool {
        for _ in 0..<100 {
            if (try? await condition()) == true { return true }
            try? await Task.sleep(for: .milliseconds(20))
        }
        return false
    }
}
