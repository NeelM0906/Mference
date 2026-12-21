import Foundation

extension AppModel {
    /// One line in the chat picker.
    public var purpose: String {
        switch self {
        case .gemma4_12b: "Everyday chat, mail and your files. Use Web for current facts."
        case .swiftQwen4: "Larger text model for complex questions, research and planning."
        case .quick: "Fast everyday chat, writing and short tasks. Turn on Web for facts and news."
        case .deep: "Harder reasoning and long documents. Slower, and uses more memory."
        case .bonsai27b: "Slower and thorough: reasoning, research and questions about your files."
        case .inkling2Mini: "Longer reasoning from a looped mixture-of-experts model."
        case .qwen4: "A large all-round model for research, plans and your files. Slower to load."
        case .minicpm5_15b: "Text chat and web search with 2.5B active parameters."
        case .minicpm5: "Very small and quick. Short replies and rewrites."
        case .minicpm5_1b: "The smallest and fastest. Short replies only."
        case .maple: "Experimental. For trying out, not for facts."
        case .apple: "Apple’s on-device model. Short chats and quick rewrites. Nothing to download."
        }
    }
}
