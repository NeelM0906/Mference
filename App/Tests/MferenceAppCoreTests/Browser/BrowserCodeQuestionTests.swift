import Foundation
@testable import MferenceAppCore
import Testing

/// A one-time code is the person's to enter, and an ordinary number is not
/// taken for one. The field's own words decide; only one that does not say
/// what it is for is judged by what stands before it.
@MainActor
@Suite struct BrowserCodeQuestionTests {
    /// However the page says that it sent one.
    @Test(arguments: ["We sent you a code. It expires in 10 minutes.", "We sent a security code to your phone", "Enter the passcode from your authenticator app", "Check your email for a code",
                      "Your code is valid until 10:45", "Type the login PIN we gave you", "Use the confirmation code from the text message", "Enter the numbers from the text message", "We texted you a 6-digit code."])
    func aCodeIsThePersonsHoweverItIsAskedFor(_ words: String) async throws {
        let (result, page) = try await BrowserReachTests.run({ .type($0, "884213") }, "<p>\(words)</p><label>Enter it here <input></label>")
        #expect(result == .needsPerson)
        #expect(try await BrowserReachTests.value(page, "document.querySelector('input').value") == "")
    }

    /// The field's own label may name where it was sent.
    @Test(arguments: ["Verify your phone", "Confirm your email address", "Sent to your mobile", "Your phone", "Number"])
    func aCodeIsThePersonsWhateverTheFieldIsCalled(_ label: String) async throws {
        #expect(try await BrowserReachTests.run({ .type($0, "884213") }, "<p>We texted you a 6-digit code.</p><label>\(label) <input></label>").0 == .needsPerson)
    }

    /// Whatever else the page says, a field that does not say what it is for is judged by the lines before it.
    @Test(arguments: ["<h1>Check your email</h1><p>Enter the code to continue.</p><input aria-label='6 digits'>", "<p>We just texted +44 7700 900123</p><label>Confirmation code <input></label>",
                      "<p>We're sending a code to +44 7700 900123</p><input>", "<p>We sent a code</p><input placeholder='Enter it here'>"])
    func aFieldThatDoesNotSayWhatItIsForIsJudgedByThePage(_ html: String) async throws {
        for code in ["884213", "884 213", "WDJB-MJHT"] { #expect(try await BrowserReachTests.run({ .type($0, code) }, html).0 == .needsPerson, "\(code)") }
    }

    /// Ordinary words beside ordinary fields are no such question.
    @Test(arguments: [("<p>Have a promo code?</p><label>Enter it here <input></label>", "SAVE10"), ("<p>We sent you a code</p><label>ZIP code <input></label>", "90210"), ("<p>Tan leather boots</p><label>ZIP <input></label>", "90210"),
                      ("<p>Forgot your password?</p><label>City <input></label>", "OSLO"), ("<p>Dates</p><label>Stay <input></label>", "5/10/2027 - 5/17/2027"),
                      ("<label>Referral code <input></label>", "ADA2027"), ("<label>Booking code <input></label>", "KX72PQ"), ("<label>Tracking code <input></label>", "1Z999AA1"), ("<label>Class code <input></label>", "abc 123"),
                      ("<label>SWIFT code <input></label>", "DEUTDEFF"), ("<div>Free shipping with code KETTLE10</div><h1>Track an order</h1><label>Order number <input></label>", "100-2345"),
                      ("<div>Free shipping with code KETTLE10</div><h1>Hotels</h1><label>Check-in <input></label>", "12 May 2027"), ("<p>We texted you a code</p><label>Phone <input></label>", "07700900123"),
                      ("<p>Enter the order number from your email.</p><label>Order number <input></label>", "100-2345"), ("<p>Enter the numbers from the email</p><label>Booking number <input></label>", "884213"),
                      ("<div>20% off with code KETTLE20. Valid until Sunday</div><label>Order number <input></label>", "100-2345"), ("<div>Use code SAVE10 in the app</div><label>Check-in <input></label>", "12 May 2027"),
                      ("<p>We will send a code to your phone</p><label>Username <input></label>", "neel0906"), ("<p>We'll text you a code to verify your phone</p><label>Address <input></label>", "12 High St"),
                      ("<p>Use code FRESH20, offer expires tonight</p><input placeholder='ZIP code'>", "90210"), ("<p>Use code FRESH20 today</p><input>", "FRESH20"), ("<p>Your booking</p><label>Confirmation code <input></label>", "KX72PQ")])
    func ordinaryTextIsNoCode(_ html: String, _ text: String) async throws {
        let (result, page) = try await BrowserReachTests.run({ .type($0, text) }, html)
        #expect(result == .done)
        #expect(try await BrowserReachTests.value(page, "document.querySelector('input').value") == text)
    }
}
