import Foundation

extension AppModel {
    /// One line in the chat picker, which lists the current models only.
    public var purpose: String {
        switch self {
        case .gemma4_12b: "Everyday chat, mail and your files. Use Web for current facts."
        case .swiftQwen4: "Larger text model for complex questions, research and planning."
        case .minicpm5_15b: "Text chat and web search with 2.5B active parameters."
        default: summary
        }
    }
}
