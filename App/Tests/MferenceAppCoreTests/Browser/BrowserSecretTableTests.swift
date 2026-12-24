import Foundation
@testable import MferenceAppCore
import Testing
import WebKit

/// What the page reader holds back and what it does not, one made-up page
/// each. Every leak and every wrong hit a review found is a line here: add
/// the next one before fixing it.
@MainActor
@Suite struct BrowserSecretTableTests {
    enum Expected: Sendable, Equatable {
        /// Known for a secret: filled in or empty, and what kind.
        case secret(BrowserControl.Secret)
        /// The page does not say what the field is: filled in or empty.
        case heldBack
        case shown(String)
    }

    /// The first control on each page.
    static let fields: [(what: String, html: String, expected: Expected)] = [
        ("password", "<label>Password <input type='password' value='hunter2secret'></label>",
         .secret(.password)),
        ("password by autocomplete", "<label>Sign in <input autocomplete='current-password' value='hunter2secret'></label>",
         .secret(.password)),
        ("password shown as dots", "<label>Memorable word <input style='-webkit-text-security:disc' value='hunter2secret'></label>",
         .secret(.password)),
        ("password in another language", "<label>Passwort <input value='hunter2secret'></label>",
         .secret(.password)),
        ("password by its id", "<label>Unlock <input id='userPassword1' value='hunter2secret'></label>",
         .secret(.password)),
        ("PIN", "<label>PIN <input value='1234'></label>",
         .secret(.password)),
        ("code by autocomplete", "<label>Enter the 6 digits <input autocomplete='one-time-code' value='884213'></label>",
         .secret(.code)),
        ("code that was texted", "<label>Enter the 6-digit code we texted you <input name='code' value='884213'></label>",
         .secret(.code)),
        ("code from an app", "<label>Enter the code from your authenticator app <input value='884213'></label>",
         .secret(.code)),
        ("recovery code", "<label>Recovery code <input value='ab12-cd34'></label>",
         .secret(.code)),
        ("code in rich text", "<div contenteditable='true' aria-label='Verification code'>884213</div>",
         .secret(.code)),
        ("code in rich text, named by the words before it", "<p>Enter your verification code</p><div contenteditable='true'>884213</div>",
         .secret(.code)),
        ("card number", "<label>Card number <input value='4242 4242 4242 4242'></label>",
         .secret(.card)),
        ("card number in a field for notes", "<label>Notes <input value='my card is 4000056655665556 ok'></label>",
         .secret(.card)),
        ("card number with dots in a field for notes", "<label>Notes <input value='4242.4242.4242.4242'></label>",
         .secret(.card)),
        ("card number in wide digits", "<label>Notes <input value='４２４２ ４２４２ ４２４２ ４２４２'></label>",
         .secret(.card)),
        ("name on a card", "<label>Name on card <input value='Ada Lovelace'></label>",
         .secret(.card)),
        ("card code by its name", "<label>Security code <input name='cvc' value='737'></label>",
         .secret(.card)),
        ("card code named by the words before it", "<div>CVC</div><input value='737'>",
         .secret(.card)),
        ("card expiry", "<label>Expiry date <input value='12/34'></label>",
         .secret(.card)),
        ("card expiry in a menu", "<label>Expiry month <select name='expMonth'><option>01</option><option selected>11</option></select></label>",
         .secret(.card)),
        ("card expiry in a month field", "<label>Valid until <input type='month' autocomplete='cc-exp' value='2027-01'></label>",
         .secret(.card)),
        ("a day with no name", "<input type='date' value='2027-01-31'>",
         .heldBack),
        ("passport", "<label>Travel document <input id='passportNumber' value='X1234567'></label>",
         .secret(.identity)),
        ("part of a social security number", "<fieldset><legend>Social Security number</legend><input name='part1' aria-label='First three digits' value='987'></fieldset>",
         .secret(.identity)),
        ("no name at all", "<input value='hunter2secret'>",
         .heldBack),
        ("named only by the words before it", "<p>Your secret word</p><input value='hunter2secret'>",
         .heldBack),
        ("named only in the page's code", "<input name='q7' value='hunter2secret'>",
         .heldBack),
        ("rich text with no name", "<div contenteditable='true'>hunter2secret</div>",
         .heldBack),
        ("name", "<label>Name <input value='Ada'></label>",
         .shown("Ada")),
        ("full name, as on a card", "<label>Full name <input value='Ada Lovelace'></label><label>Name on card <input value='Ada Lovelace'></label>",
         .shown("Ada Lovelace")),
        ("mobile number with a count of digits", "<label>10-digit mobile number <input value='5551234567'></label>",
         .shown("5551234567")),
        ("mobile number with a hint", "<label>Mobile <input title='10 digits' value='5551234567'></label>",
         .shown("5551234567")),
        ("ZIP code", "<label>5-digit ZIP code <input value='94107'></label>",
         .shown("94107")),
        ("ZIP code, digits behind it", "<label>ZIP code (5 digits) <input value='94107'></label>",
         .shown("94107")),
        ("discount code", "<label>Discount code <input value='SAVE10'></label>",
         .shown("SAVE10")),
        ("first name, as shown on a passport", "<fieldset><legend>Traveller details (as shown on passport)</legend><label>First name (as shown on passport) <input value='Ada'></label></fieldset>",
         .shown("Ada")),
        ("country of a passport", "<label>Passport country <input value='Norway'></label>",
         .shown("Norway")),
        ("email by its type", "<input type='email' value='ada@example.com'>",
         .shown("ada@example.com")),
        ("city by autocomplete", "<input autocomplete='address-level2' value='Oslo'>",
         .shown("Oslo")),
        ("a day", "<label>Day <input type='date' value='2027-01-31'></label>",
         .shown("2027-01-31")),
        ("rich text", "<div contenteditable='true' aria-label='Message'><div>Dear Ada</div><div>See you</div><span style='display:none'>planted</span></div>",
         .shown("Dear Ada See you")),
        ("a menu with no name", "<select><option>Small</option><option selected>Large</option></select>",
         .shown("Large")),
    ]

    /// The whole text read from each page.
    static let texts: [(what: String, html: String, expected: String)] = [
        ("password in the text", "<input type='password' aria-label='Password' value='hunter2secret'><p>You typed hunter2secret just now</p>",
         "You typed [hidden] just now"),
        ("password from a hidden twin", "<input type='password' value='hunter2secret' style='display:none'><p>hunter2secret</p>",
         "[hidden]"),
        ("password with characters nobody sees", "<input type='password' aria-label='Password' value='hunter2secret'><p>hunter2&#8205;secret</p>",
         "[hidden]"),
        ("the longer of two passwords", "<input type='password' aria-label='A' value='hunter2'><input type='password' aria-label='B' value='hunter2secret'><p>hunter2secret and hunter2</p>",
         "[hidden] and [hidden]"),
        ("short PIN beside a word", "<label>PIN <input value='1234'></label><p><span>PIN</span><span>1234</span></p>",
         "PIN\nPIN[hidden]"),
        ("card code as a word of its own", "<label>CVC <input value='737'></label><p>737</p><p>Total 7370</p>",
         "CVC\n[hidden]\nTotal 7370"),
        ("card number of nobody's field", "<p>Card 4242 4242 4242 4242 12/34 is saved</p>",
         "Card [hidden] 12/34 is saved"),
        ("card number with characters nobody sees", "<p>4242&#8203;4242&#8203;4242&#8203;4242</p>",
         "[hidden]"),
        ("card drawn in four pieces", "<label>Card number <input value='4242 4242 4242 4242'></label>\(grid(Array(repeating: "4242", count: 4)))",
         "Card number\n[hidden]\n[hidden]\n[hidden]\n[hidden]"),
        ("card drawn in four pieces without a field", "<p>Saved</p>\(grid(["4000&#8203;", "0566", "5566", "5556"]))<p>2027</p>",
         "Saved\n[hidden]\n[hidden]\n[hidden]\n[hidden]\n2027"),
        ("card drawn digit by digit", "\(grid("4242424242424242".map(String.init)))",
         Array(repeating: "[hidden]", count: 16).joined(separator: "\n")),
        ("Amex in its own groups", "<label>Card number <input value='378282246310005'></label><p>3782 822463 10005</p>",
         "Card number\n[hidden]"),
        ("Amex with dots", "<label>Card number <input value='378282246310005'></label><p>3782.822463.10005</p><p>Order 5512</p>",
         "Card number\n[hidden].[hidden].[hidden]\nOrder 5512"),
        ("expiry of a drawn card", "<label>Expiry <input autocomplete='cc-exp' value='12/34'></label><p>VALID 12/34</p>",
         "Expiry\nVALID [hidden]"),
        ("rich text that is held back", "<p>Hello</p><div contenteditable='true'>884213</div><p>Thanks</p>",
         "Hello\nThanks"),
        ("name on a card", "<label>Name on card <input value='Ada Lovelace'></label><p>Hello Ada Lovelace</p>",
         "Name on card\nHello Ada Lovelace"),
        ("calendar", "\(grid((1...31).map(String.init)))",
         (1...31).map(String.init).joined(separator: "\n")),
        ("shoe sizes", "\(grid((36...45).map(String.init)))",
         (36...45).map(String.init).joined(separator: "\n")),
        ("years", "\(grid(["2023", "2024", "2025", "2026"]))",
         "2023\n2024\n2025\n2026"),
        ("dates and a phone number", "<p>24.12.2026–31.12.2026, 2026-12-24 2026-12-31, +44 7700 900123</p>",
         "24.12.2026–31.12.2026, 2026-12-24 2026-12-31, +44 7700 900123"),
    ]

    static func grid(_ items: [String]) -> String {
        "<div style='display:grid'>" + items.map { "<div>\($0)</div>" }.joined() + "</div>"
    }

    @Test func fieldsSayOnlyWhatTheyMay() async throws {
        let page = try await BrowserTestPage.showing(""), reader = BrowserPageReader()
        for (what, html, expected) in Self.fields {
            try await page.replaceBody(html)
            let control = try #require(try await reader.read(page.webView).controls.first, "\(what)")
            #expect(control.isFilled == true, "\(what)")
            let found: Expected = if let secret = control.secret { .secret(secret) } else if let value = control.value { .shown(value) } else { .heldBack }
            #expect(found == expected, "\(what)")
        }
    }

    /// What was typed is nowhere in the reading, not only out of the field.
    @Test func whatIsHeldBackIsNowhereInTheReading() async throws {
        let page = try await BrowserTestPage.showing(""), reader = BrowserPageReader()
        let typed = ["hunter2secret", "1234", "884213", "ab12", "4242", "4000056655665556", "737", "12/34", "X1234567", "987", "2027-01"]
        for (what, html, expected) in Self.fields {
            if case .shown = expected { continue }
            try await page.replaceBody(html)
            let reading = try await reader.read(page.webView)
            // Numbers of controls and pages may hold the same digits.
            let words = [reading.title, reading.text, reading.urgent] + reading.controls.flatMap { control in
                [control.name, control.shownAs, control.near, control.hint, control.value].compactMap(\.self)
            }
            for secret in typed { #expect(!words.contains { $0.contains(secret) }, "\(what) shows \(secret)") }
        }
    }

    @Test func textHidesCopiesOfSecretsAndNothingElse() async throws {
        let page = try await BrowserTestPage.showing(""), reader = BrowserPageReader()
        for (what, html, expected) in Self.texts {
            try await page.replaceBody(html)
            #expect(try await reader.read(page.webView).text == expected, "\(what)")
        }
    }
}
