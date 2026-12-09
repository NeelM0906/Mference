import Foundation

extension AppModel {
    /// What the model is for, one line in the chat's picker (board 7, issue
    /// #9). Each line says, in general terms, only what the 2026-12-06
    /// review measured and never more: Quick was fast and good at everyday
    /// chat but unreliable on facts without Web; MiniCPM5 15B loaded fast and
    /// was more careful with facts, and strong with Web; Bonsai worked
    /// through files and research thoroughly but slowly; Qwen 4 was a large
    /// all-round model that takes long to load; Maple was fluent but often
    /// wrong. Models the review did not run keep a plain description.
    public var purpose: String {
        switch self {
        case .quick: "Fast everyday chat, writing and short tasks. Turn on Web for facts and news."
        case .deep: "Harder reasoning and long documents. Slower, and uses more memory."
        case .bonsai27b: "Slower and thorough: reasoning, research and questions about your files."
        case .inkling2Mini: "Longer reasoning from a looped mixture-of-experts model."
        case .qwen4: "A large all-round model for research, plans and your files. Slower to load."
        case .minicpm5_15b: "Loads fast and is more careful with facts. Good with Web for research."
        case .minicpm5: "Very small and quick. Short replies and rewrites."
        case .minicpm5_1b: "The smallest and fastest. Short replies only."
        case .maple: "Experimental. For trying out, not for facts."
        case .apple: "Apple’s on-device model. Short chats and quick rewrites. Nothing to download."
        }
    }
}
