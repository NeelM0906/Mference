import Foundation

extension EngineServicing {
    /// Share the chat model for short jobs. Opening mail or scanning a page
    /// never triggers a cold load, and an explicit job uses the first
    /// installed product model if there isn't already one in memory.
    func everydayModel(residentOnly: Bool = false, preferred: AppModel? = nil) async -> ModelOption? {
        let options = await models().filter { $0.model.isCurrent }
        if let preferred, let choice = options.first(where: { $0.model == preferred }) {
            switch choice.availability {
            case .loaded: return choice
            case .ready, .loading, .unloading: return residentOnly ? nil : choice
            case .notInstalled: return nil
            }
        }
        if let loaded = options.first(where: { $0.availability == .loaded }) { return loaded }
        guard !residentOnly else { return nil }
        if let loading = options.first(where: { $0.availability == .loading }) { return loading }
        for model in AppModel.engineModels {
            if let option = options.first(where: { $0.model == model && $0.availability == .ready }) {
                return option
            }
        }
        return nil
    }

    func requireEverydayModel(preferred: AppModel? = nil) async throws -> ModelOption {
        guard let selected = await everydayModel(preferred: preferred) else {
            throw AssistantModelError.noModelAvailable(
                reason: "No compatible model is ready. Check this Mac’s models in Settings > Models.")
        }
        return selected
    }
}
