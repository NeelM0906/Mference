import Foundation

extension AppServices {
    /// The chat's change tools (harness D1) over the models the screens
    /// show: Calendar's week model, the one Notes store, and Mail's compose
    /// card. An event, a to-do, a note or a draft made in a chat is the same
    /// one the person then sees, and a mail is only ever left as a draft.
    /// Without Apple services (a test host) only Notes is offered.
    public var changeTools: [any ToolPlugin] {
        AppleChangeTools.plugins(calendar: apple?.calendar, notes: notes, mail: apple?.mail.composer)
    }
}
