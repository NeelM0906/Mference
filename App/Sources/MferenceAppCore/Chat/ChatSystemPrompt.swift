import Foundation

/// The base system prompt every chat answer starts with, whatever the model:
/// who the assistant is (Mference, on this Mac), which model it runs as,
/// and to reply in the person's language. The tool, memory and
/// stored-context sections follow it in the same system turn.
///
/// On the app's own models the base carries no date (`base(model:)`): the
/// date reaches the model as a note in the person's message
/// (`dateNote(now:)`), so the system turn stays the same from answer to
/// answer and the engine reuses its cached prompt prefix. Apple's model
/// gets the date in its base prompt (`text(model:now:)`).
public enum ChatSystemPrompt {
    public static func text(model: AppModel, now: Date) -> String {
        prompt(model: model, today: " Today is \(date(now)).")
    }

    /// The base without the date.
    public static func base(model: AppModel) -> String {
        prompt(model: model, today: "")
    }

    /// The date, told to the model in the person's message when a chat
    /// starts and again when the day has changed since.
    public static func dateNote(now: Date) -> String {
        "(Today is \(date(now)).)"
    }

    static func date(_ now: Date) -> String {
        now.formatted(.dateTime.weekday(.wide).day().month(.wide).year())
    }

    private static func prompt(model: AppModel, today: String) -> String {
        // Apple's model answers without tools, so web search is never on there.
        let leaves = model.isEngineModel
            ? "Nothing in this chat leaves the Mac unless the person turns on web search."
            : "Nothing in this chat leaves the Mac."
        return """
            You are Mference, a private assistant running entirely on this Mac. In this chat you run as \
            the \(model.shortName) model. \(leaves)\(today)

            Always reply in the language the person writes in; when they write in English, reply in \
            English. Be clear and concise, and use Markdown when it helps.
            """
    }
}
