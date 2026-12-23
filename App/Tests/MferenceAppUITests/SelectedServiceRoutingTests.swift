#if DEBUG
import AppKit
@testable import MferenceAppCore
@testable import MferenceAppUI
@testable import MferenceMac
import Testing

/// Runs the provider on a synthetic named pasteboard. Launch Services
/// registration and cold delivery still require a separate installed-app check.
@MainActor @Suite struct SelectedServiceRoutingTests {
    @MainActor private final class Fixture {
        let engine = ScriptedEngineService(fallback: .init(content: "Thursday [1]."))
        let store = SelectedDraftStore(url: URL.temporaryDirectory.appending(path: UUID().uuidString))
        let file = URL.temporaryDirectory.appending(path: UUID().uuidString + ".txt")
        let window = SelectedReviewWindow(show: { _ in })
        let controller: SelectedReviewController
        let services: AppServices
        let chat: ChatViewModel

        init() throws {
            let container = try AppModelContainer.inMemory()
            services = AppServices(engine: engine, settings: AppSettings(store: InMemorySettingsStore()),
                                   permissions: FakePermissionBroker(), modelContainer: container)
            chat = ChatViewModel(service: engine, store: ConversationStore(container: container))
            controller = SelectedReviewController(window: window, store: store)
            try Data("Harbor Friday".utf8).write(to: file)
        }

        func close() {
            controller.close()
            try? store.forget()
            try? FileManager.default.removeItem(at: file)
        }

        func submit(_ item: any NSPasteboardWriting) throws -> Task<Void, Never> {
            let board = NSPasteboard(name: .init("ai.mference.tests.routing.\(UUID().uuidString)"))
            defer { board.releaseGlobally() }
            board.clearContents()
            try #require(board.writeObjects([item]))
            var delivery: Task<Void, Never>?
            let service = SelectionService { selection in
                delivery = self.controller.enqueue(selection, services: self.services, chat: self.chat)
            }
            var error: NSString?
            service.askSelection(board, userData: nil, error: &error)
            try #require(error == nil)
            return try #require(delivery)
        }
    }

    @Test(arguments: [(false, true), (true, false), (true, true)])
    func queuedHandoffsCannotCrossAChangeOfSession(startPrivate: Bool, endPrivate: Bool) async throws {
        let fixture = try Fixture()
        defer { fixture.close() }
        fixture.chat.newChat(isPrivate: startPrivate)
        let session = fixture.chat.reviewSession
        let text = try fixture.submit("Previous text" as NSString)
        let file = try fixture.submit(fixture.file as NSURL)
        // No actor suspension until both the handoffs and the transition.
        fixture.chat.setPrivate(!startPrivate)
        if startPrivate == endPrivate {
            fixture.chat.setPrivate(endPrivate)
            try #require(fixture.chat.reviewSession != session)
        }
        try #require(fixture.chat.isPrivate == endPrivate)
        await text.value
        await file.value
        #expect(fixture.controller.flow == nil && fixture.window.window == nil)
        let current = try fixture.submit("Current text" as NSString)
        await current.value
        let flow = try #require(fixture.controller.flow)
        #expect(flow.isPrivate == endPrivate)
        #expect(flow.sources.map(\.text) == ["Current text"])
        #expect(fixture.engine.requests.isEmpty && !fixture.store.hasFile)
        await fixture.engine.shutdown()
    }

    @Test func repeatedHandoffsRespectAnEditedUnsentDraft() async throws {
        let fixture = try Fixture()
        defer { fixture.close() }
        let first = try fixture.submit("Cedar Thursday" as NSString)
        await first.value
        let flow = try #require(fixture.controller.flow)
        let host = try #require(fixture.window.window)
        let next = try fixture.submit(fixture.file as NSURL)
        await next.value
        try #require(flow.sources.map(\.text) == ["Cedar Thursday", "Harbor Friday"])
        let selected = flow.sources
        flow.question = "When is Cedar?"
        await flow.ask()
        flow.editAnswer()
        try #require(flow.editing)
        let draft = "Edited locally. Do not replace."
        flow.draft = draft
        let text = try fixture.submit("Unrelated text" as NSString)
        await text.value
        #expect(flow.message?.contains("wasn’t added") == true)
        flow.draft = draft + " Another edit."
        #expect(flow.message == nil)
        // A missing URL would produce a file error if editing failed to guard the read.
        let missing = URL.temporaryDirectory.appending(path: UUID().uuidString + ".txt")
        let file = try fixture.submit(missing as NSURL)
        await file.value
        #expect(flow.message?.contains("wasn’t added") == true)
        #expect(fixture.controller.flow === flow && fixture.window.window === host)
        #expect(flow.editing && !flow.isSaved && flow.draft == draft + " Another edit.")
        #expect(flow.sources == selected && flow.question == "When is Cedar?")
        #expect(fixture.engine.requests.count == 1 && !fixture.store.hasFile)
        await fixture.engine.shutdown()
    }
}
#endif
