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

    /// Offered once per day, on the first suitable question.
    public static func dateNote(now: Date) -> String {
        "(Today is \(date(now)).)"
    }

    /// A clock appended to pasted notes looks like part of the source.
    /// Leave today's note pending for the next question unless the person
    /// asks about a date outside the source. Never edit the person's text,
    /// prior notes or the shared prompt prefix.
    @MainActor
    static func dateAnchor(for message: StoredMessage?) -> Int? {
        guard let message else { return nil }
        let text = message.content
        // A separate paragraph, a quoted block, or labeled speech lines.
        let block = text.range(of: #"(?m)\R\h*\R|[:：]\h*\R|^\h*(?:>|~~~|```)"#, options: .regularExpression)
        let speakerLine = #"(?m)^\h*\p{L}[\p{L}\h.'’-]{0,40}[:：]\h*[^/\s]"#
        var request = String(text[..<(block?.lowerBound ?? text.endIndex)])
        if request.contains(where: \.isNewline),
           let speaker = request.range(of: speakerLine, options: .regularExpression) {
            request.removeSubrange(speaker.lowerBound...)
        }
        // The person's question may also follow a block or a greeting.
        // Exclude questions attributed to a speaker or in a block quote.
        if block != nil,
           let last = text.range(of: #"\R\h*\R\h*[^>\s][^\r\n]*[?？؟]\h*$"#, options: .regularExpression),
           text[last].range(of: speakerLine, options: .regularExpression) == nil {
            request += " " + String(text[last])
        }
        let instruction = request.replacingOccurrences(
            of: #""[^"]+"|“[^“”]+”|‘[^‘’]+’|«[^«»]+»|「[^「」]+」"#, with: " ", options: .regularExpression)
        guard message.attachmentsJSON != nil || instruction != text else { return message.index }
        let range = NSRange(instruction.startIndex..., in: instruction)
        return dates?.firstMatch(in: instruction, range: range) == nil ? nil : message.index
    }

    @MainActor private static let dates = try? NSDataDetector(types: NSTextCheckingResult.CheckingType.date.rawValue)

    static func date(_ now: Date) -> String {
        now.formatted(.dateTime.weekday(.wide).day().month(.wide).year())
    }

    private static func prompt(model: AppModel, today: String) -> String {
        // Apple's model answers without tools, so web search is never on there.
        let leaves = model.isEngineModel
            ? "Nothing in this chat leaves the Mac unless the person turns on web search."
            : "Nothing in this chat leaves the Mac."
        return """
            You are Mference, a private assistant running entirely on this Mac. You use \
            the \(model.shortName) model. \(leaves)\(today)

            Always reply in the language the person writes in. Be concise. Use Markdown when helpful. \
            When summarizing, quote each task's deadline as written. Resolve relative dates only \
            from a clear source date.
            """
    }
}
