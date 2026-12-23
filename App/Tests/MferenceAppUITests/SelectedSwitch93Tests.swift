#if DEBUG
import Foundation
@testable import MferenceAppCore
@testable import MferenceAppUI
@testable import MferenceMac
import Testing

/// Scripted ownership check. No production models, signed bundle, or live content.
/// Keep the first and second selections in the same ordinary privacy session.
@MainActor @Suite struct SelectedSwitch93Tests {
    @Test(arguments: [AppModel.minicpm5_15b, .swiftQwen4], [false, true])
    func freshAndReusedReviewAfterPicker(_ initial: AppModel, _ reuse: Bool) async throws {
        let values = InMemorySettingsStore([
            AppSettings.Key.defaultModel: initial.rawValue,
            AppSettings.Key.lastChatModel: initial.rawValue,
            AppSettings.Key.offlineMode: true,
            AppSettings.Key.filesInNewChats: true,
        ])
        let settings = AppSettings(store: values)
        let engine = ScriptedEngineService(options: [
            ModelOption(model: initial, availability: .ready),
            ModelOption(model: .gemma4_12b, availability: .ready),
        ], fallback: .init(content: "Green [1]."))
        let services = AppServices(engine: engine, settings: settings, permissions: FakePermissionBroker(),
                                   modelContainer: try AppModelContainer.inMemory())
        let chat = ChatViewModel(service: services.chatEngine, store: ConversationStore(container: services.modelContainer),
                                 defaultModel: { settings.defaultModel }, newChatDefaults: settings)
        let store = SelectedDraftStore(url: URL.temporaryDirectory.appending(path: UUID().uuidString))
        let controller = SelectedReviewController(window: SelectedReviewWindow(show: { _ in }), store: store)
        defer {
            controller.close()
            chat.stopObserving()
            try? store.forget()
        }
        chat.start()
        await waitUntil("the scripted catalog") { !chat.isReadingFirstModelList }
        try #require(chat.model == initial)
        await controller.open(.text("The first square is green."), services: services, chat: chat)
        let original = try #require(controller.flow)
        original.question = "What color is the first square?"
        await original.ask()
        try #require(engine.requests.count == 1)
        let first = engine.requests[0]
        #expect(first.model == initial)
        #expect(first.options.thinking == nil)
        #expect(first.options.tools.isEmpty)
        if !reuse { controller.close() }

        LiveChatHarness(chat: chat).selectModel(.gemma4_12b)
        try #require(chat.model == .gemma4_12b)
        // No direct flow.selectModel call or manual render to mask a stale owner.
        await controller.open(.text("The second square is green."), services: services, chat: chat)
        let flow = try #require(controller.flow)
        #expect((flow === original) == reuse)
        #expect(flow.sources.count == (reuse ? 2 : 1))
        #expect(flow.answer.isEmpty)
        flow.question = "What color is the second square?"
        #expect(flow.displayedModel == .gemma4_12b)
        #expect(flow.model == chat.model)
        await flow.ask()
        try #require(engine.requests.count == 2)
        let second = engine.requests[1]
        #expect(second.model == .gemma4_12b)
        #expect(second.options.thinking == false)
        #expect(second.options.tools.isEmpty)
        #expect(second.turns.last?.content?.contains("The second square is green.") == true)
        let restored = AppSettings(store: values)
        #expect(restored.lastChatModel == .gemma4_12b)
        #expect(restored.defaultModel == initial)
        #expect(restored.filesInNewChats && restored.offlineMode)
        await controller.shutdown()
        await engine.shutdown()
    }
}
#endif
