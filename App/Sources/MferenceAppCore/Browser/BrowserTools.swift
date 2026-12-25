import Foundation

/// What the browser tools look like to the model. They promise reading only.
enum BrowserTools {
    static let area = ToolArea(id: "browser", summary: "look at web pages in a window: read again, scroll, go back.")

    static let open = spec("browser_open", "Open a web page in Mference's browser window and read it, also one that shows its text only through scripts. "
        + "Returns the page's text and its links. It only reads: it cannot press, fill in, sign in or send.",
        ["url": .text("The full address, from the person, a search result or a link on the open page."),
         "goal": .text("What this is for, in a few words the person reads: Opening hours of the museum.")], title: "Open a page in the browser", mayBeAllowed: false)

    static let read = spec("browser_read", "Read the open page again, as it is now.", [:], title: "Read the page")

    static let scroll = spec("browser_scroll", "Scroll the open page and read what is there.",
                             ["direction": .choice(["down", "up"])], title: "Scroll the page")

    static let back = spec("browser_back", "Go back to the page before and read it.", [:], title: "Go back a page")

    static let all = [open, read, scroll, back]

    static let nothingOpen = "No page is open. Open one with browser_open."
    static let askThem = "If it is needed, ask the person to press Take over in the browser window and do it, and end your answer there."

    private enum Property {
        case text(String), choice([String])

        var schema: ToolJSON {
            switch self {
            case .text(let about): .object(["type": .string("string"), "description": .string(about)])
            case .choice(let options): .object(["type": .string("string"), "enum": .array(options.map(ToolJSON.string))])
            }
        }
    }

    /// Every argument is required and none may be added: a call says all it does.
    /// Only opening a page asks, once per site and chat: "Allow for this chat"
    /// covers that site, and nothing in Settings covers all of them.
    private static func spec(_ name: String, _ description: String, _ properties: [String: Property], title: String, mayBeAllowed: Bool = true) -> ToolSpec {
        let schema: [String: ToolJSON] = [
            "type": .string("object"), "properties": .object(properties.mapValues(\.schema)),
            "required": .array(properties.keys.sorted().map(ToolJSON.string)), "additionalProperties": .bool(false),
        ]
        return ToolSpec(definition: ToolDefinition(name: name, description: description, parameters: .object(schema)), effect: .leavesMac, title: title,
                        note: mayBeAllowed ? nil : "asks once per site", mayBeAllowed: mayBeAllowed)
    }
}
