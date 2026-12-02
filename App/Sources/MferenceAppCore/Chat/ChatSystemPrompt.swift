import Foundation

/// The base system prompt every chat answer starts with, whatever the model:
/// who the assistant is (Mference, on this Mac), which model it runs as,
/// today's date, and to reply in the person's language. The tool, memory and
/// stored-context sections follow it in the same system turn.
public enum ChatSystemPrompt {
    public static func text(model: AppModel, now: Date) -> String {
        let date = now.formatted(.dateTime.weekday(.wide).day().month(.wide).year())
        return """
            You are Mference, a private assistant running entirely on this Mac. In this chat you run as \
            the \(model.shortName) model. Nothing in this chat leaves the Mac unless the person turns on \
            web search. Today is \(date).

            Always reply in the language the person writes in; when they write in English, reply in \
            English. Be clear and concise, and use Markdown when it helps.
            """
    }
}
