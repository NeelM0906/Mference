import AppKit
@testable import MferenceAppCore
@testable import MferenceAppUI
@testable import MferenceMac
import SwiftUI
import Testing

@MainActor
@Suite struct SelectedReviewWindowTests {
    /// AppKit would order a real sheet onscreen. Simulate the window's sheet
    /// queue while keeping the real controller, close delegate and host view.
    private final class SheetHost: NSWindow {
        var pending: [NSWindow] = []
        var ended: [(NSWindow, NSApplication.ModalResponse)] = []
        override var sheets: [NSWindow] { pending }
        override var attachedSheet: NSWindow? { pending.first }
        override func endSheet(_ sheetWindow: NSWindow, returnCode: NSApplication.ModalResponse) {
            ended.append((sheetWindow, returnCode))
            pending.removeAll { $0 === sheetWindow }
        }
    }

    @Test func privacyChangeCancelsTheSourceInspectorAndItsSheetsBeforeReleasingTheFlow() async throws {
        func host() -> SheetHost {
            SheetHost(contentRect: NSRect(origin: .zero, size: FindMetrics.panelSize),
                      styleMask: [.titled, .closable], backing: .buffered, defer: true)
        }
        let root = host(), inspector = host(), queued = host(), nested = host()
        let owner = SelectedReviewWindow(show: { _ in }, makeWindow: { root })
        let services = AppServices.preview()
        let chat = ChatViewModel(service: services.engine, store: ConversationStore(container: services.modelContainer))
        let controller = SelectedReviewController(window: owner, store: .privateSession)
        chat.newChat(isPrivate: true)
        await controller.open(.text("Private excerpt"), services: services, chat: chat)
        let flow = try #require(controller.flow)
        root.pending = [inspector, queued]
        inspector.pending = [nested]
        #expect(!owner.windowShouldClose(root))
        #expect(root.ended.isEmpty)
        chat.newChat(isPrivate: false)
        #expect(root.ended.map { $0.0 } == [queued, inspector])
        #expect(inspector.ended.map { $0.0 } == [nested])
        #expect((root.ended + inspector.ended).allSatisfy { $0.1 == .cancel })
        #expect(flow.sources.isEmpty && controller.flow == nil && owner.window == nil)
        #expect(!root.isVisible && !inspector.isVisible && !nested.isVisible && !queued.isVisible)
        await services.engine.shutdown()
    }

    @Test func switchingPrivacyWhileDiscardIsPendingInvalidatesBothTheDraftAndReply() async throws {
        let engine = ScriptedEngineService(fallback: .init(content: "Price confirmed [1]."))
        let services = AppServices(engine: engine, settings: AppSettings(store: InMemorySettingsStore()),
                                   permissions: FakePermissionBroker(), modelContainer: try AppModelContainer.inMemory())
        let chat = ChatViewModel(service: engine, store: ConversationStore(container: services.modelContainer))
        let store = SelectedDraftStore(url: URL.temporaryDirectory.appending(path: UUID().uuidString))
        defer { try? store.forget() }
        var reply: SelectedReviewWindow.Reply?
        var presented: NSAlert?
        let owner = SelectedReviewWindow(show: { _ in }, beginSheet: { alert, _, completion in
            presented = alert
            reply = completion
        })
        let controller = SelectedReviewController(window: owner, store: store)
        chat.newChat(isPrivate: true)
        await controller.open(.text("Price confirmed"), services: services, chat: chat)
        let flow = try #require(controller.flow)
        flow.question = "What was confirmed?"
        await flow.ask()
        flow.editAnswer()
        try #require(flow.editing)
        flow.draft += " A private edit."
        let old = try #require(owner.window)
        try #require(!owner.windowShouldClose(old))
        let completion = try #require(reply)
        chat.newChat(isPrivate: false)
        #expect(controller.flow == nil && owner.window == nil)
        #expect(flow.draft.isEmpty && flow.sources.isEmpty && flow.answer.isEmpty)
        await controller.open(.text("Ordinary excerpt"), services: services, chat: chat)
        let next = try #require(controller.flow)
        withExtendedLifetime(presented) { completion(.alertSecondButtonReturn) }
        #expect(controller.flow === next)
        #expect(next.sources.map(\.text) == ["Ordinary excerpt"])
        #expect(!store.hasFile)
        controller.close()
        await engine.shutdown()
    }

    @Test func userCloseAsksOnlyForUnsavedEditsAndKeepEditingWinsByDefault() throws {
        var unsaved = false
        var prompts: [NSAlert] = []
        var reply: SelectedReviewWindow.Reply?
        var closed = 0
        let owner = SelectedReviewWindow(show: { _ in }, beginSheet: { alert, _, completion in
            prompts.append(alert)
            reply = completion
        })
        owner.present(content: Text("Draft"), shouldDiscard: { unsaved }, onClose: { closed += 1 })
        let window = try #require(owner.window)
        #expect(owner.windowShouldClose(window))
        #expect(prompts.isEmpty)
        unsaved = true
        #expect(!owner.windowShouldClose(window))
        #expect(!owner.windowShouldClose(window))
        #expect(prompts.count == 1)
        let alert = try #require(prompts.first)
        #expect(alert.messageText == "Discard unsaved draft?")
        #expect(alert.buttons.map(\.title) == ["Keep Editing", "Discard"])
        #expect(alert.buttons.first?.keyEquivalent == "\r")
        reply?(.alertFirstButtonReturn)
        #expect(owner.window === window)
        #expect(closed == 0)
        #expect(!owner.windowShouldClose(window))
        #expect(prompts.count == 2)
        reply?(.alertSecondButtonReturn)
        #expect(owner.window == nil)
        #expect(closed == 1)
    }

    @Test func privacyCloseIgnoresPendingAndLateAnswers() throws {
        var reply: SelectedReviewWindow.Reply?
        var closed = 0
        let owner = SelectedReviewWindow(show: { _ in }, beginSheet: { _, _, completion in reply = completion })
        owner.present(content: Text("Private draft"), shouldDiscard: { true }, onClose: { closed += 1 })
        let first = try #require(owner.window)
        #expect(!owner.windowShouldClose(first))
        owner.close()
        #expect(closed == 1)
        owner.present(content: Text("Next draft"), shouldDiscard: { true }, onClose: { closed += 1 })
        let second = try #require(owner.window)
        reply?(.alertSecondButtonReturn)
        #expect(owner.window === second)
        owner.close()
        #expect(closed == 2)
    }

    @Test func repeatedPresentationKeepsOneDraftAndCloseReleasesItExactlyOnce() throws {
        // Exercise the actual window and delegate without ordering it on screen.
        var presentations: [NSWindow] = []
        let owner = SelectedReviewWindow(show: { presentations.append($0) })
        #expect(owner.window == nil)
        var closed = 0
        owner.present(content: Text("First draft"), onClose: { closed += 1 })
        let first = try #require(owner.window)
        let host = try #require(first.contentView)
        #expect(first.title == "Ask about sources")
        #expect(!first.isRestorable)
        #expect(first.styleMask.contains(.closable))
        #expect(first.styleMask.contains(.resizable))
        #expect(!first.isVisible)
        owner.present(content: Text("Should not replace the first draft"), onClose: { Issue.record("Duplicate close") })
        #expect(presentations.count == 2)
        #expect(presentations.allSatisfy { $0 === first })
        #expect(first.contentView === host)
        first.close()
        #expect(first.contentView !== host)
        #expect(owner.window == nil)
        #expect(closed == 1)
        owner.close()
        #expect(closed == 1)
        owner.present(content: Text("New draft"), onClose: { closed += 1 })
        #expect(owner.window !== first)
        owner.close()
        #expect(closed == 2)
        #expect(owner.window == nil)
    }
}
