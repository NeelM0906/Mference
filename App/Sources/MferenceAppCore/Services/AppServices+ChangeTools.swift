import Foundation

extension AppServices {
    /// The chat's change tools (harness D1) over the models the screens
    /// show: Calendar's week model, the one Notes store, and Mail's compose
    /// card. An event, a to-do, a note or a draft made in a chat is the same
    /// one the person then sees, and a mail is only ever left as a draft.
    /// Without Apple services (a test host) only Notes is offered.
    public var changeTools: [any ToolPlugin] { changeTools(mailTools: OpenAgentFeatures.mailTools) }

    /// `mailTools`: also finding and reading mail, which tests and evals ask
    /// for before the app offers it. Never a source made here: previews, tests
    /// and evals would read the mailbox of whoever runs them.
    public func changeTools(mailTools: Bool) -> [any ToolPlugin] {
        AppleChangeTools.plugins(calendar: apple?.calendar, notes: notes, mail: apple?.mail.composer)
            + (mailTools ? [apple?.mailTools].compactMap(\.self) : [])
    }
}
