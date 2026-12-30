import Foundation
@testable import MferenceAppCore
import Testing

/// Whether what a page sends is what the person was shown.
@Suite struct BrowserFormContentTests {
    static let form = BrowserFormContent(method: "POST", address: "https://shop.example/contact", fields: [
        .init(label: "Name", value: "Ada  Lovelace", isHidden: false, name: "name"),
        .init(label: "Message", value: "Is it 100% steel?\nThanks & bye", isHidden: false, name: "message"),
        .init(label: "token", value: "a+b=c", isHidden: true, name: "token"),
    ])

    private static let encoded = "name=Ada++Lovelace&message=Is+it+100%25+steel%3F%0D%0AThanks+%26+bye&token=a%2Bb%3Dc"

    /// Sent the way the form itself is.
    private func covers(_ body: String) -> Bool { Self.form.covers(.form, method: "POST", address: Self.form.address!, body: body) }

    @Test func onlyTheCompleteFormIsCovered() {
        #expect(covers(Self.encoded))
        #expect(!covers(#"{"contact":{"name":"Ada  Lovelace","tags":["Is it 100% steel?\nThanks & bye"]},"token":"a+b=c","note":""}"#))
        #expect(covers("--X1\r\nContent-Disposition: form-data; name=\"name\"\r\n\r\nAda  Lovelace\r\n--X1\r\n"
            + "Content-Disposition: form-data; name=\"message\"\r\n\r\nIs it 100% steel?\r\nThanks & bye\r\n--X1\r\n"
            + "Content-Disposition: form-data; name=\"token\"\r\n\r\na+b=c\r\n--X1--\r\n"))
        #expect(!covers(""))
    }

    @Test(arguments: ["name=Ada++Lovelace&phone=07700900123", #"{"name":"Ada  Lovelace","newsletter":true}"#, #"{"name":"Ada  Lovelace","total":24}"#,
                      "Ada  Lovelace", "{not json", "--X1\r\nno name here\r\n\r\nvalue\r\n--X1--"])
    func anythingElseIsNot(_ body: String) { #expect(!covers(body)) }

    /// A file's name can say something too, and no field shows it.
    @Test func aFileIsNotWhatWasShown() {
        func file(_ name: String, _ content: String) -> String { "--X1\r\nContent-Disposition: form-data; name=\"f\"; filename=\(name)\r\n\r\n\(content)\r\n--X1--\r\n" }
        #expect(!covers(file("\"\"", "")), "an unlisted field is still a change")
        #expect(!covers(file("\"order 900.txt\"", "")) && !covers(file("\"\"", "Ada  Lovelace")) && !covers(file("order", "")))
    }

    /// Where it goes and what it asks for are part of what the person read.
    @Test func anotherAddressOrAnotherRequestIsNotCovered() {
        func covers(_ route: BrowserSend.Route, _ method: String, _ address: String) -> Bool { Self.form.covers(route, method: method, address: address, body: Self.encoded) }
        #expect(covers(.form, "POST", "https://shop.example/contact#top"))
        for address in ["https://shop.example/contact?amount=900", "https://shop.example/order"] { #expect(!covers(.form, "POST", address), "\(address)") }
        #expect(!covers(.form, "GET", "https://shop.example/contact"))
        // A script must use the approved address and method too.
        #expect(!covers(.request, "POST", "https://api.shop.example/v1/contact") && !covers(.request, "PUT", "https://shop.example/contact?name=Ada%20Lovelace"))
        #expect(!covers(.request, "POST", "https://api.shop.example/v1/contact?amount=900") && !covers(.request, "DELETE", "https://shop.example/contact"))
    }

    @Test func aBadlyWrittenBodyDoesNotCrash() {
        for body in ["=", "&", "a=%", "a=%zz&b", "--", "-----", "[", "[]", "\u{0}=1", "a==b"] { _ = BrowserBody.fields(in: body) }
        #expect(BrowserBody.fields(in: "a=%zz&b")?.map(\.value) == ["%zz", ""])
    }

    @Test func oneSiteIsToldFromAnother() throws {
        func url(_ text: String) -> URL? { URL(string: text) }
        #expect(BrowserSite.isSame(url("https://www.shop.example/a"), url("https://api.shop.example/b")))
        #expect(BrowserSite.isSame(url("https://www.shop.co.uk/a"), url("https://pay.shop.co.uk/b")))
        #expect(!BrowserSite.isSame(url("https://a.co.uk"), url("https://b.co.uk")))
        #expect(!BrowserSite.isSame(url("https://shop.example"), url("https://shop.example.evil.test")))
        #expect(!BrowserSite.isSame(url("http://10.0.0.1"), url("http://20.0.0.1")))
        #expect(!BrowserSite.isSame(url("about:blank"), url("about:blank")))
        #expect(BrowserSite.name(of: url("http://[::1]:8080/a")) == "::1")
        // Two names that look alike never read alike.
        #expect(BrowserSite.name(of: url("https://pаypal.com/login")) == "xn--pypal-4ve.com")
        #expect(BrowserSite.name(of: url("https://PayPal.com./login")) == "paypal.com")
    }

    // MARK: Read from a page

    @MainActor
    func content(pressing name: String, on html: String) async throws -> BrowserFormContent? {
        let page = try await BrowserTestPage.showing(html, at: "http://shop.example/contact/")
        let reading = try await BrowserPageReader().read(page.webView)
        let control = try #require(reading.controls.first { $0.name == name })
        return try await BrowserFormContent.read(pressing: [control.number], in: page.webView)[control.number]
    }

    @MainActor
    @Test func approvalBindsTheNamedFieldsAndOperation() async throws {
        let reading = try await content(pressing: "Save", on: """
        <form method="post" action="save"><label>City <input name="home" value="Oslo"></label>
        <label>Other city <input name="work" value="Paris"></label><button>Save</button></form>
        """)
        let form = try #require(reading)
        let address = try #require(form.address)
        let approved = "home=Oslo&work=Paris"
        for route in [BrowserSend.Route.form, .request] {
            #expect(form.covers(route, method: "POST", address: address, body: approved))
            for body in ["city=Oslo&work=Paris", "home=Paris&work=Oslo", "home=Oslo", "home=Oslo&work=Paris&work=Paris",
                         "home=Oslo&work=Paris&extra=", "home=Oslo+&work=Paris"] {
                #expect(!form.covers(route, method: "POST", address: address, body: body), "\(body)")
            }
            #expect(!form.covers(route, method: "PUT", address: address, body: approved))
            #expect(!form.covers(route, method: "POST", address: address + "/other", body: approved))
        }
    }

    @MainActor
    @Test func repeatedOptionsAndEmptyButtonValuesKeepTheirNames() async throws {
        let reading = try await content(pressing: "Save", on: """
        <form method="post" action="save"><label>Colors <select multiple name="color">
        <option selected value="r">Red</option><option selected value="b">Blue</option></select></label>
        <button name="save">Save</button></form>
        """)
        let form = try #require(reading)
        let address = try #require(form.address)
        #expect(form.covers(.form, method: "POST", address: address, body: "color=r&color=b&save="))
        for changed in ["color=r&color=b", "color=b&color=r&save=", "color=Red&color=Blue&save="] {
            #expect(!form.covers(.form, method: "POST", address: address, body: changed))
        }
    }

    @MainActor
    @Test(arguments: [false, true])
    func externalSubmitControlsKeepTheirOwnFormPosition(imageFirst: Bool) async throws {
        let page = try await BrowserTestPage.showing("""
            <input value="elsewhere"><form id="f" action="save" method="post"><input name="city" value="Oslo"></form>
            <input form="f" type="submit" name="submitter" value="Save">
            <input form="f" type="image" name="picture" alt="Picture" width="100" height="40">
            <button type="button">Other</button>
            """, at: "http://shop.example/contact/")
        let reading = try await BrowserPageReader().read(page.webView)
        let numbers = try ["Save", "Other", "Picture"].map { title in
            try #require(reading.controls.first { $0.name == title }).number
        }
        let order = imageFirst ? Array(numbers.reversed()) : numbers
        let forms = try await BrowserFormContent.read(pressing: order, in: page.webView)
        let save = try #require(forms[numbers[0]])
        let picture = try #require(forms[numbers[2]])
        let address = try #require(save.address)
        #expect(save.covers(.form, method: "POST", address: address, body: "city=Oslo&submitter=Save"))
        #expect(!picture.covers(.form, method: "POST", address: address, body: "city=Oslo&picture.x=1&picture.y=2"))
    }

    /// Everything the form sends is shown, also what the page fills in out of
    /// sight and what a menu sends in place of the words it shows.
    @MainActor
    @Test func everyFieldOfAFormIsShown() async throws {
        let form = try await content(pressing: "Send", on: """
        <input aria-label="Search the shop" value="kettle">
        <form action="send" method="post"><input type="hidden" name="token" value="a+b"><label>Name <input name="n" value="Ada"></label>
        <label>Topic <select name="t"><option value="7">Repairs</option></select></label><label>Message <textarea name="m">Two
        lines</textarea></label><label><input type="checkbox" name="news" value="yes" checked>News by email</label><label><input type="checkbox" name="x">Other</label>
        <label>Phone <input name="p"></label><input disabled name="d" value="off"><button formaction="/send-now">Send</button></form>
        """)
        #expect(form?.method == "POST")
        #expect(form?.address == "http://shop.example/send-now")
        #expect(form?.secret == nil)
        #expect(form?.fields.map(\.label) == ["token", "Name", "Topic", "Topic, as sent", "Message", "News by email", "Phone"])
        #expect(form?.fields.map(\.value) == ["a+b", "Ada", "Repairs", "7", "Two\nlines", "yes", ""])
        #expect(form?.fields.map(\.isHidden) == [true, false, false, true, false, false, false])
        #expect(form?.covers(.form, method: "POST", address: "http://shop.example/send-now", body: "token=a%2Bb&n=Ada&t=7&m=Two%0D%0Alines&news=yes&p=") == true)
    }

    @MainActor
    @Test func aFormWithASecretShowsNoneOfItAndSaysSo() async throws {
        let form = try await content(pressing: "Sign in", on: """
        <form><label>Email <input value="ada@example.com"></label><label>Password <input type="password" value="hunter2secret"></label><button>Sign in</button></form>
        """)
        #expect(form?.secret == .password)
        #expect(form?.fields == [])
        // Nor one that carries a copy of it out of sight.
        let copy = try await content(pressing: "Go", on: """
        <input type="password" aria-label="Password" value="hunter2secret"><form><input type="hidden" name="p" value="x:hunter2secret"><button>Go</button></form>
        """)
        #expect(copy?.secret == .password)
        #expect(copy?.fields == [])
        // An empty one is no reason to stop: a newsletter box beside a sign-in.
        let empty = try await content(pressing: "Go", on: "<form><label>Email <input value='ada@example.com'></label><input type='password' aria-label='Password'><button>Go</button></form>")
        #expect(empty?.secret == nil)
        #expect(empty?.fields.map(\.value) == ["ada@example.com"])
    }

    /// Many pages send by script, without a form around the fields.
    @MainActor
    @Test func withoutAFormEverythingFilledInOnThePageIsShown() async throws {
        let form = try await content(pressing: "Save", on: "<label>City <input value='Oslo'></label><input type='hidden' value='x'><div><button>Save</button></div>")
        #expect(form?.fields == [.init(label: "City", value: "Oslo", isHidden: false)])
    }

    /// Many forms, or a few long ones, fill neither a card nor the app's memory.
    @MainActor
    @Test func aFormLongerThanAnyoneReadsIsThePersons() async throws {
        let html = (0..<4).map { "<form><textarea>\(String(repeating: "word ", count: 20_000))</textarea><button>Send \($0)</button></form>" }.joined()
        let page = try await BrowserTestPage.showing(html, at: "http://shop.example/"), reading = try await BrowserPageReader().read(page.webView)
        let forms = try await BrowserFormContent.read(pressing: reading.controls.filter { $0.kind == .button }.map(\.number), in: page.webView)
        #expect(forms.sorted { $0.key < $1.key }.map(\.value.isTooLong) == [false, true, true, true])
        #expect(forms.values.filter(\.isTooLong).flatMap(\.fields).isEmpty)
    }
}
