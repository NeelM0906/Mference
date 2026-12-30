import Foundation

/// Something on a page a person could press, fill in or choose from.
struct BrowserControl: Sendable, Hashable, Decodable {
    enum Kind: String, Sendable, Hashable, Decodable {
        case link, button, field, menu, checkbox, `switch`, radio, tab, menuItem, option, slider, file
        /// The page styles or scripts it as a control without saying what it is.
        case clickable
    }

    /// What a field asks for that only the person enters.
    enum Secret: String, Sendable, Hashable, Decodable {
        case password
        /// A one-time or sign-in code.
        case code
        case card
        /// A passport, social security or other government number.
        case identity
    }

    var number: Int
    var kind: Kind
    /// Its label; when it has none, the closest words the page offers.
    var name: String
    /// The words the person sees on it, when they do not match its label.
    var shownAs: String?
    /// The words around it, when another control has the same kind and name.
    var near: String?
    /// "email", "date": what a field takes, when it is not plain text.
    var type: String?
    var hint: String?
    var secret: Secret?
    /// Fields, menus and files only.
    var isFilled: Bool?
    /// What it holds, for the few fields and menus that may tell
    /// (`BrowserPageReader`). Never present when `secret` is set.
    var value: String?
    /// The first choices of a menu, and how many there are in all.
    var choices: [String]?
    var choiceCount: Int?
    var isOn: Bool?
    var isOpen: Bool?
    var isDisabled: Bool?
    var isRequired: Bool?
    var isInvalid: Bool?
    /// The other site a link leads to, or its scheme ("mailto:").
    var leadsTo: String?
    /// A web link without a script, download or button role.
    var isPlainLink: Bool?
    /// Links only: the whole address, when it may be told.
    var address: String?
    /// It stands in the site's own menus, header or footer.
    var isAround: Bool?
}

/// What `BrowserPageReader` found on a page. Every text in it was written by
/// the page and is untrusted.
struct BrowserPageReading: Sendable, Hashable, Decodable {
    /// Site and path. The rest of an address can hold a sign-in token.
    var address: String
    var title: String
    /// In page order, at most `BrowserPageReader.maxControls`.
    var controls: [BrowserControl]
    /// Controls on the page, the ones not listed included.
    var controlCount: Int
    /// Sites whose frames the reading leaves out.
    var embedded: [String]
    /// An open dialog and short notices ("Added to cart").
    var urgent: String
    var text: String
    /// `text` leaves out what comes before, or after.
    var startsLater: Bool
    var endsEarlier: Bool
    /// The page was too large to read to its end.
    var isCut: Bool
    var isAtTop: Bool
    var isAtBottom: Bool
}

extension BrowserPageReading {
    /// The reading for the model. What the page wrote stands inside the
    /// untrusted-content markers, controls apart from text, so a line of text
    /// cannot pass for a control. The lines outside them are Mference's.
    var forModel: String {
        var parts = [Self.fenced("Page:", ["Address: \(Self.line(address))", "Title: \(Self.line(title))"])]
        // Apart from the address, or a notice could give another one.
        if !urgent.isEmpty { parts.append(Self.fenced("In front of the page, or just announced on it:", Self.lines(urgent))) }
        if controls.isEmpty {
            parts.append("The page has no controls Mference can use.")
        } else {
            parts.append(Self.fenced("Controls, by number:", controls.map(\.forModel)))
        }
        if controlCount > controls.count {
            parts.append("Only the \(controls.count) controls nearest to what is on screen are listed, of \(controlCount). Scroll to reach the others.")
        }
        if !embedded.isEmpty {
            parts.append(Self.fenced("Parts of the page Mference cannot read or use come from:", embedded.map(Self.line)))
        }
        let written = Self.lines(text)
        if written.isEmpty {
            parts.append("The page has no text Mference can read.")
        } else {
            parts.append(Self.fenced(startsLater ? "Text, from where the page is scrolled to:" : "Text:", written))
        }
        if endsEarlier { parts.append("The text goes on. Scroll down and read again for more.") }
        if isCut { parts.append("The page is very large: its end was not read.") }
        return parts.joined(separator: "\n")
    }

    /// The same page to a person: numbers are new in every reading.
    func saysTheSame(as other: BrowserPageReading) -> Bool {
        func plain(_ reading: BrowserPageReading) -> BrowserPageReading {
            var reading = reading
            for index in reading.controls.indices { reading.controls[index].number = 0 }
            return reading
        }
        return plain(self) == plain(other)
    }

    /// Characters of links in one reading that only looks.
    static let maxLinkCharacters = 4_000

    /// The reading for a browser that cannot press or fill in anything: the
    /// text, where the links lead, and what the menus offer. No numbers, and
    /// no word of buttons and fields.
    var forLookingUp: String {
        var parts = [Self.fenced("Page:", ["Address: \(Self.line(address))", "Title: \(Self.line(title))"])]
        if !urgent.isEmpty { parts.append(Self.fenced("In front of the page, or just announced on it:", Self.lines(urgent))) }
        let written = Self.lines(text)
        if written.isEmpty {
            parts.append("The page has no text Mference can read.")
        } else {
            parts.append(Self.fenced(startsLater ? "Text, from where the page is scrolled to:" : "Text:", written))
        }
        if endsEarlier { parts.append("The text goes on. Scroll down for more.") }
        if isCut { parts.append("The page is very large: its end was not read.") }
        let menus = controls.compactMap(\.menuForLookingUp)
        if !menus.isEmpty { parts.append(Self.fenced("Menus, with their choices:", menus)) }
        let links = linksForLookingUp
        if !links.told.isEmpty { parts.append(Self.fenced("Links, to open with browser_open:", links.told)) }
        if links.isCut { parts.append("The page has more links. Scroll to reach the others.") }
        if !embedded.isEmpty { parts.append(Self.fenced("Parts of the page Mference cannot read come from:", embedded.map(Self.line))) }
        return parts.joined(separator: "\n")
    }

    /// Each address once, the page's own before the site's menus.
    private var linksForLookingUp: (told: [String], isCut: Bool) {
        var told: [String] = [], seen: Set<String> = [], room = Self.maxLinkCharacters
        for link in controls.filter({ $0.isAround != true }) + controls.filter({ $0.isAround == true }) {
            guard let line = link.linkForLookingUp, let address = link.address, seen.insert(address).inserted else { continue }
            room -= line.count
            if room < 0 { return (told, true) }
            told.append(line)
        }
        return (told, controlCount > controls.count)
    }

    private static func fenced(_ label: String, _ lines: [String]) -> String {
        let markers = WebToolbox.markers()
        return ([label, markers.start] + lines + [markers.end]).joined(separator: "\n")
    }

    private static func lines(_ text: String) -> [String] {
        text.split(separator: "\n").map { line(String($0)) }.filter { !$0.isEmpty }
    }

    /// By unicode scalar: to a search by character, a bracket or a quote with
    /// an accent after it is another character.
    private static var footnote: Regex<(Substring, Substring)> { /\[(\d{1,4})\]/.matchingSemantics(.unicodeScalar) }
    fileprivate static var quote: Regex<Substring> { /["“”]/.matchingSemantics(.unicodeScalar) }

    /// Page text as one line that cannot close the markers, hide characters or
    /// pass for one of the chat's source numbers ("[2]").
    fileprivate static func line(_ text: String) -> String {
        WebToolbox.neutralize(ToolPresentation.line(text, limit: nil).replacing(footnote) { "(\($0.1))" })
    }
}

extension BrowserControl {
    /// "12 field "Email" (email, required): empty".
    var forModel: String {
        var text = "\(number) \(kind.word) \(Self.quoted(name))"
        if let shownAs { text += ", shown as \(Self.quoted(shownAs))" }
        if let near { text += ", near \(Self.quoted(near))" }
        if let leadsTo { text += ", leads to \(BrowserPageReading.line(leadsTo))" }
        let notes = [type.map(BrowserPageReading.line), isRequired == true ? "required" : nil, isInvalid == true ? "not accepted" : nil,
                     isDisabled == true ? "cannot be used now" : nil, isOpen.map { $0 ? "open" : "closed" }].compactMap(\.self)
        if !notes.isEmpty { text += " (\(notes.joined(separator: ", ")))" }
        if let secret {
            text += ": \(isFilled == true ? "filled in" : "empty"), a \(secret.word) only the person can enter"
        } else if let value {
            text += ": \(Self.quoted(value))"
        } else if let isFilled {
            text += isFilled ? ": filled in" : ": empty"
        } else if let isOn {
            text += isOn ? ": on" : ": off"
        }
        if let hint { text += ", hint \(Self.quoted(hint))" }
        if let choices, !choices.isEmpty {
            text += "; choices: " + choices.map(Self.quoted).joined(separator: ", ")
            if let choiceCount, choiceCount > choices.count { text += " and \(choiceCount - choices.count) more" }
        }
        return text
    }

    fileprivate var linkForLookingUp: String? {
        guard let address else { return nil }
        return "\(Self.quoted(name))\(near.map { ", near \(Self.quoted($0))" } ?? ""): \(BrowserPageReading.line(address))"
    }

    fileprivate var menuForLookingUp: String? {
        guard let choices, !choices.isEmpty else { return nil }
        let more = (choiceCount ?? 0) - choices.count
        return "\(Self.quoted(name)): " + choices.map(Self.quoted).joined(separator: ", ") + (more > 0 ? " and \(more) more" : "")
    }

    /// A name cannot end its own quotes and add words of its own after them.
    private static func quoted(_ text: String) -> String {
        let inside = BrowserPageReading.line(text).replacing(BrowserPageReading.quote, with: "'")
        return "\"\(inside)\""
    }
}

extension BrowserControl.Kind {
    var word: String {
        switch self {
        case .menuItem: "menu item"
        case .file: "file upload"
        case .clickable: "clickable text"
        default: rawValue
        }
    }
}

extension BrowserControl.Secret {
    var word: String {
        switch self {
        case .password: "password"
        case .code: "one-time code"
        case .card: "card detail"
        case .identity: "government ID"
        }
    }
}
