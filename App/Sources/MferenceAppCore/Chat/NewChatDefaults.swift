import Foundation

/// What a new chat starts with (owner decision 2026-12-06): the model picked
/// last and the Files setting carry over from chat to chat, saved across
/// launches. Web never carries over: each chat opts in on its own (L7).
/// `AppSettings` keeps them in the app.
@MainActor
public protocol NewChatDefaults: AnyObject {
    /// The model last picked for a chat; nil until one is picked.
    var lastChatModel: AppModel? { get set }
    /// Whether Files was on where it was last switched.
    var filesInNewChats: Bool { get set }
}

extension ChatViewModel {
    /// The note a new chat shows when the model picked last is no longer
    /// installed and the chat starts on `fallback` instead.
    public static func modelGoneNote(_ missing: AppModel, fallback: AppModel) -> String {
        "\(missing.shortName) isn’t installed on this Mac any more, so new chats use \(fallback.shortName)."
    }
}
