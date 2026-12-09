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
    /// The note a new chat shows when the model picked last cannot be used
    /// and the chat starts on `fallback` instead. `reason` is the picker's
    /// reason for the model, when it has one.
    public static func modelGoneNote(_ missing: AppModel, fallback: AppModel, reason: String? = nil) -> String {
        if missing == .apple {
            return "\(missing.shortName) isn’t available right now, so new chats use \(fallback.shortName)."
        }
        if let reason, UnusableInstall.isUnusable(reason) {
            return "\(missing.shortName) can’t be used where it is now, so new chats use \(fallback.shortName). "
                + "Settings › Models says why."
        }
        return "\(missing.shortName) isn’t installed on this Mac any more, so new chats use \(fallback.shortName)."
    }
}
