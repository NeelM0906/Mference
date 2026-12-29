import Foundation

/// A short job bound to one model for both attribution and generation.
struct EngineTextModel: AssistantTextModel {
    let engine: any EngineServicing
    let model: AppModel

    init(engine: any EngineServicing, model: AppModel = .gemma4_12b) {
        self.engine = engine
        self.model = model
    }

    var kind: AssistantModelKind {
        switch model {
        case .minicpm5_15b: .minicpm5_15b
        case .swiftQwen4: .swiftQwen4
        case .k2Horizon_3_7b: .k2Horizon_3_7b
        case .museGlimmer30B: .museGlimmer30B
        default: .gemma4_12b
        }
    }

    func availability() async -> AssistantAvailability {
        guard model.isCurrent, let option = await engine.models().first(where: { $0.model == model }) else {
            return .unavailable(reason: "Check this Mac’s models in Settings > Models.")
        }
        if case .notInstalled(let reason) = option.availability { return .unavailable(reason: reason) }
        return .available
    }

    func complete(_ request: AssistantRequest) async throws -> String {
        guard model.isCurrent else { throw AssistantModelError.noModelAvailable(reason: "Choose an installed model.") }
        let turns = [ChatTurn(role: .system, content: request.instructions),
                     ChatTurn(role: .user, content: request.prompt)]
        var options = MferenceAppCore.GenerationOptions(thinking: false,
                                                        maximumCompletionTokens: request.maximumTokens,
                                                        temperature: Float(request.temperature))
        options.allowsReasoningHeadroom = true
        var streamed = ""
        do {
            for try await update in engine.generate(model: model, turns: turns, options: options) {
                switch update {
                case .content(let text): streamed += text
                case .completed(let summary):
                    try Task.checkCancellation()
                    guard summary.finish == .stop else { throw AssistantModelError.unreadableAnswer }
                    return summary.content.isEmpty ? streamed : summary.content
                case .prepared, .reasoning, .toolCall: break
                }
            }
        } catch let error as EngineServiceError {
            switch error {
            case .requestTooLarge: throw AssistantModelError.inputTooLong
            default: throw AssistantModelError.noModelAvailable(reason: error.userMessage)
            }
        }
        // A cancelled stream may end without throwing: never return the
        // partial text as an answer.
        try Task.checkCancellation()
        throw AssistantModelError.unreadableAnswer
    }
}
