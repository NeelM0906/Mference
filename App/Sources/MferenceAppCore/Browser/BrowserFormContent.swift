import Foundation
import WebKit

/// Every field a press would send, and where, for the person to read first.
struct BrowserFormContent: Sendable, Hashable {
    struct Field: Sendable, Hashable, Decodable {
        /// What the person sees beside the field, or the page's own name for
        /// one that is not on screen.
        var label: String
        var value: String
        /// The page fills this in itself, out of sight.
        var isHidden: Bool
        /// The exact submitted name. A label or an unnamed control is display-only.
        var name: String?
    }

    var method: String
    /// Where its form goes; nil when the control is in no form.
    var address: String?
    var fields: [Field]
    /// The first secret it holds. Only the person sends that.
    var secret: BrowserControl.Secret?
    /// More than Mference shows, so only the person sends it.
    var isTooLong = false
    /// The control is its form's own button for sending.
    var isSubmit = false

    private struct Answer: Decodable {
        struct Form: Decodable { var fields: [Field], secret: BrowserControl.Secret?, isTooLong: Bool }
        struct Control: Decodable { var number: Int, form: Int, position: Int?, method: String, address: String?, fields: [Field], secret: BrowserControl.Secret?, isSubmit: Bool }
        var forms: [Form], controls: [Control]
    }

    /// What pressing each of these controls would send, read from the page
    /// without the page noticing. Controls that are gone are missing. The page
    /// remembers it too, so a press can be bound to it
    /// (`BrowserPageActions.Check.send`).
    @MainActor
    static func read(pressing numbers: [Int], in webView: WKWebView, limit: Duration = .seconds(10)) async throws -> [Int: BrowserFormContent] {
        let json = try await BrowserScript.run(BrowserFormScript.source, arguments: ["numbers": numbers], in: webView, limit: limit)
        guard let answer = try? JSONDecoder().decode(Answer.self, from: Data(json.utf8)) else { throw BrowserPageError.unreadable }
        var contents: [Int: BrowserFormContent] = [:]
        for control in answer.controls where answer.forms.indices.contains(control.form) {
            let form = answer.forms[control.form], secret = form.secret ?? control.secret
            var fields = form.fields
            if secret == nil, !form.isTooLong, !control.fields.isEmpty {
                // Image buttons are absent from form.elements. Show the button
                // and hold the actual coordinate fields for a separate approval.
                let position = control.position ?? fields.count
                guard (0...fields.count).contains(position) else { continue }
                fields.insert(contentsOf: control.fields, at: position)
            }
            contents[control.number] = BrowserFormContent(method: control.method, address: control.address,
                                                          fields: secret == nil ? fields : [], secret: secret,
                                                          isTooLong: form.isTooLong, isSubmit: control.isSubmit)
        }
        return contents
    }

    /// The kind of secret, typed on this page, that `send` carries. Asked of
    /// the page, because what was typed there is not known outside of it.
    @MainActor
    static func secret(in send: BrowserSend, on webView: WKWebView) async throws -> BrowserControl.Secret? {
        let body = BrowserBody.values(in: send.body) ?? [send.body, send.body.removingPercentEncoding ?? ""]
        let kind = try await BrowserScript.run(BrowserFormScript.secretSource, arguments: ["texts": body + [send.address, send.address.removingPercentEncoding ?? ""]], in: webView)
        return BrowserControl.Secret(rawValue: kind)
    }

    /// The approval covers one exact operation. Keep repeated names in order
    /// and distinguish missing fields from fields submitted with an empty value.
    /// Scripts with their own destination or JSON payload get a separate review.
    func covers(_ route: BrowserSend.Route, method sentMethod: String, address sentAddress: String, body: String) -> Bool {
        guard route == .form || route == .request, !isTooLong, secret == nil,
              let address, address.withoutFragment.utf8.elementsEqual(sentAddress.withoutFragment.utf8),
              sentMethod == method, method == "POST" || method == "GET",
              let sent = BrowserBody.formFields(in: body) else { return false }
        let submitted = fields.filter { $0.name != nil }
        guard submitted.count == sent.count else { return false }
        return zip(submitted, sent).allSatisfy { shown, actual in
            guard let name = shown.name else { return false }
            return name.utf8.elementsEqual(actual.name.utf8)
                && Self.formValue(shown.value).utf8.elementsEqual(Self.formValue(actual.value).utf8)
        }
    }

    /// HTML form submission converts textarea line breaks to CRLF.
    private static func formValue(_ text: String) -> String {
        text.replacingOccurrences(of: "\r\n", with: "\n")
    }

    /// A hint for how long to wait, never permission to send. Look for a
    /// longer value or all visible values in the submitted request.
    func isRecognized(in sent: [String]) -> Bool {
        let sent = Set(sent.map(Self.plain)), seen = fields.filter { !$0.isHidden }.map { Self.plain($0.value) }.filter { !$0.isEmpty }
        return seen.contains { $0.count > 3 && sent.contains($0) } || (!seen.isEmpty && seen.allSatisfy(sent.contains))
    }

    private static func plain(_ text: String) -> String {
        text.split(whereSeparator: \.isWhitespace).joined(separator: " ")
    }
}

/// Reads what a request carries, in the three ways pages write it.
enum BrowserBody {
    /// The named values of `body`; nil when it is written some other way.
    static func fields(in body: String) -> [(name: String, value: String)]? {
        if body.isEmpty { return [] }
        if let first = body.first(where: { !$0.isWhitespace }), first == "{" || first == "[" {
            guard let object = try? JSONSerialization.jsonObject(with: Data(body.utf8)) else { return nil }
            let json = ToolJSON(jsonObject: object)
            // One name twice: this side keeps one of the two, the server may take the other.
            guard names(writtenIn: body) == names(in: json) else { return nil }
            return leaves(of: json, name: "")
        }
        return formFields(in: body)
    }

    /// A form can submit URL-encoded or multipart fields. Flattening a JSON
    /// object into display strings would lose types and nesting.
    static func formFields(in body: String) -> [(name: String, value: String)]? {
        if body.isEmpty { return [] }
        if body.hasPrefix("--") { return multipart(body) }
        guard body.first != "{", body.first != "[" else { return nil }
        guard body.contains("="), !body.contains(where: \.isWhitespace) else { return nil }
        return body.split(separator: "&").map { pair in
            let sides = pair.split(separator: "=", maxSplits: 1, omittingEmptySubsequences: false).map(decoded)
            return (sides[0], sides.count > 1 ? sides[1] : "")
        }
    }

    private static func decoded(_ text: Substring) -> String {
        let spaced = text.replacingOccurrences(of: "+", with: " ")
        return spaced.removingPercentEncoding ?? spaced
    }

    /// How many names the text writes: every string with a colon behind it.
    private static func names(writtenIn json: String) -> Int {
        var count = 0, isInside = false, isEscaped = false, isAfterText = false
        for byte in json.utf8 {
            if isInside {
                if isEscaped { isEscaped = false } else if byte == UInt8(ascii: "\\") { isEscaped = true } else if byte == UInt8(ascii: "\"") { (isInside, isAfterText) = (false, true) }
            } else if byte == UInt8(ascii: "\"") {
                (isInside, isAfterText) = (true, false)
            } else if isAfterText, byte == UInt8(ascii: ":") {
                (count, isAfterText) = (count + 1, false)
            } else if ![0x20, 0x09, 0x0A, 0x0D].contains(byte) {
                isAfterText = false
            }
        }
        return count
    }

    private static func names(in json: ToolJSON) -> Int {
        switch json {
        case .object(let object): object.values.reduce(object.count) { $0 + names(in: $1) }
        case .array(let items): items.reduce(0) { $0 + names(in: $1) }
        default: 0
        }
    }

    /// Every text and number in a JSON value, named by its path. Yes, no and
    /// nothing count too: "newsletter: true" is something being sent.
    private static func leaves(of json: ToolJSON, name: String) -> [(name: String, value: String)] {
        switch json {
        case .object(let object):
            object.keys.sorted().flatMap { leaves(of: object[$0]!, name: name.isEmpty ? $0 : "\(name).\($0)") }
        case .array(let items):
            items.enumerated().flatMap { leaves(of: $1, name: "\(name)[\($0)]") }
        case .string(let text): [(name, text)]
        default: [(name, json.canonicalText)]
        }
    }

    private static func multipart(_ body: String) -> [(name: String, value: String)]? {
        let text = body.replacingOccurrences(of: "\r\n", with: "\n")
        guard let boundary = text.split(separator: "\n", maxSplits: 1).first, boundary.count > 2 else { return nil }
        var found: [(name: String, value: String)] = []
        let parts = text.components(separatedBy: String(boundary)).dropFirst()
        // Something behind the end is something nobody is shown.
        guard let end = parts.last, end.hasPrefix("--"), end.dropFirst(2).allSatisfy(\.isWhitespace) else { return nil }
        for part in parts.dropLast() {
            // No browser writes a longer header, and a pattern takes its time with one.
            guard let gap = part.range(of: "\n\n"), part[..<gap.lowerBound].utf8.count < 2_000,
                  let name = part[..<gap.lowerBound].firstMatch(of: /(?i)content-disposition:[^\n]*[; ]name="([^"\n]*)"/) else { return nil }
            var value = String(part[gap.upperBound...])
            if value.hasSuffix("\n") { value.removeLast() }
            // A file has a name of its own, which no field shows. A field for one that was left empty has none.
            if let file = part[..<gap.lowerBound].firstMatch(of: /(?i)[; ]filename\*?=(?:"([^"\n]*)"|[^;\n]*)/), !(file.1?.isEmpty ?? false) || !value.isEmpty { return nil }
            found.append((String(name.1), value))
        }
        return found
    }

    static func values(in body: String) -> [String]? { fields(in: body)?.map(\.value) }
}
