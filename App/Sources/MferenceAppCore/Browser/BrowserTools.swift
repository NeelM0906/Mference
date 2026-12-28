import Foundation

/// What the browser tools look like to the model. Together they stay well
/// under an area's 2,500 tokens (`ToolAreaList.limit`).
enum BrowserTools {
    static let area = ToolArea(id: "browser", summary: "use web pages: fill in forms, choose, press buttons, go through steps.")

    static let open = spec("browser_open", "Open a page in Mference's browser window. "
        + "Returns text and links, or numbered controls when actions are enabled.",
        ["url": .text("The full address, from the person, a search result or the page that is open."),
         "goal": .text("What this is for, in a few words the person reads: Booking a table for two.")], title: "Open a page in the browser", mayBeAllowed: false)

    static let read = spec("browser_read", "Read the open page again: its controls with new numbers, and its text.", [:], title: "Read the page")

    static let scroll = spec("browser_scroll", "Scroll the open page and read what is there.",
                             ["direction": .choice(["down", "up"])], title: "Scroll the page")

    static let back = spec("browser_back", "Go back to the page before.", [:], title: "Go back a page")

    static let click = spec("browser_click", "Press a control that commits to nothing: a link, search, filter, sort, tab, next page, quantity or "
        + "add to cart. For anything else use browser_submit.", ["number": number], title: "Press on the page", runsInReadOnly: false)

    static let type = spec("browser_type", "Fill in one field; replaces what is in it. One line, and it never sends the form. "
        + "Never for passwords, codes, card numbers or IDs: the person enters those.",
        ["number": number, "text": .text("Exactly what the field should hold; empty clears it.")], title: "Fill in a field", runsInReadOnly: false)

    static let select = spec("browser_select", "Choose from a menu on the page.",
                             ["number": number, "choice": .text("One of the menu's choices, as listed.")], title: "Choose on the page", runsInReadOnly: false)

    static let submit = spec("browser_submit", "Press a control that sends, books, confirms, saves or deletes, or let through what the page is "
        + "waiting to send. The person is shown everything and asked every time. Never for placing an order: the person does that.",
        ["number": number, "what": .text("What this does, in a few words for the person.")], effect: .sends, title: "Send from the page")

    static let actions = [click, type, select, submit]
    static let all = [open, read, scroll, back] + actions
    static let nothingOpen = "No page is open for you. Open one with browser_open."
    static let askThem = "If it is needed, ask the person to do it in the browser window, and end your answer there."

    private static let number = Property.number("The control's number in the latest reading.")

    private enum Property {
        case text(String), number(String), choice([String])

        var schema: ToolJSON {
            switch self {
            case .text(let about): .object(["type": .string("string"), "description": .string(about)])
            case .number(let about): .object(["type": .string("integer"), "description": .string(about)])
            case .choice(let options): .object(["type": .string("string"), "enum": .array(options.map(ToolJSON.string))])
            }
        }
    }

    /// Every argument is required and none may be added: a call says all it does.
    /// Opening a page asks once per site and chat. Submitting always asks. "Allow for this chat"
    /// covers that site, and nothing in Settings covers all of them.
    private static func spec(_ name: String, _ description: String, _ properties: [String: Property], effect: ToolEffect = .leavesMac,
                             title: String, mayBeAllowed: Bool = true, runsInReadOnly: Bool = true) -> ToolSpec {
        let schema: [String: ToolJSON] = [
            "type": .string("object"), "properties": .object(properties.mapValues(\.schema)),
            "required": .array(properties.keys.sorted().map(ToolJSON.string)), "additionalProperties": .bool(false),
        ]
        return ToolSpec(definition: ToolDefinition(name: name, description: description, parameters: .object(schema)), effect: effect, title: title,
                        note: mayBeAllowed ? nil : "asks once per site", leavesMac: true, mayBeAllowed: mayBeAllowed, runsInReadOnly: runsInReadOnly)
    }
}
