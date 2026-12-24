import Foundation
@testable import MferenceAppCore
@testable import MferenceAppUI
@testable import MferenceMac
import Testing

@MainActor @Suite struct SelectedReviewRuntimeTests {
    @Test func serviceHandoffUsesOneWindowAndPrivacyClosesTheOldScope() async throws {
        let services = AppServices.preview()
        let chat = ChatViewModel(service: services.engine, store: ConversationStore(container: services.modelContainer))
        let window = SelectedReviewWindow(show: { _ in })
        let store = SelectedDraftStore(url: URL.temporaryDirectory.appending(path: UUID().uuidString))
        defer { try? store.forget() }
        let controller = SelectedReviewController(window: window, store: store)
        await controller.open(.text("Internal test sheet"), services: services, chat: chat)
        let first = try #require(controller.flow)
        #expect(!first.isPrivate)
        #expect(first.sources.count == 1)
        await controller.open(.text("A second selection"), services: services, chat: chat)
        #expect(first.sources.count == 2)
        chat.newChat(isPrivate: true)
        #expect(controller.flow == nil)
        #expect(first.sources.isEmpty)
        await controller.open(.empty, services: services, chat: chat)
        let second = try #require(controller.flow)
        #expect(first.sources.isEmpty)
        #expect(second.isPrivate && second.sources.isEmpty)
        #expect(window.window?.isVisible == false)
        controller.close()
        #expect(controller.flow == nil)
        await services.engine.shutdown()
    }
}
