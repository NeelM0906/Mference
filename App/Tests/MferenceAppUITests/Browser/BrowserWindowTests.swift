import AppKit
import MferenceAppCore
@testable import MferenceAppUI
import MferenceDesign
import SwiftUI
import Testing

/// The browser window on a made-up errand: no page of the web is loaded.
@MainActor
@Suite(.serialized) struct BrowserWindowTests {
    // MARK: Pictures

    static var question: some View {
        ComposerApprovalCard(request: ApprovalCardRequest(question: "Press “Confirm booking”?", systemImage: "globe", previewTitle: "trattoria-lume.example",
            previewDetail: "Date: Friday, January 8\nTime: 7:00 PM\nGuests: 2\nName: Alex Rivera\nPhone: (555) 010-0142", mayAllowForChat: false)) { _ in }
    }

    static func picture(_ errand: PreviewBrowserErrand, _ name: String, size: CGSize = MFLayout.defaultWindow, _ scheme: ColorScheme = .light) throws {
        try HarnessSnapshotTests.render(BrowserWindowView(model: errand) { question }, name: name, size: size, colorScheme: scheme)
    }

    @Test func everyPhaseIsDrawnInLightAndDark() throws {
        for (phase, name) in [(BrowserPhase.asking, "asking"), (.working, "working"), (.personHasPage, "person"), (.finished, "finished"), (.stopped, "stopped")] {
            try Self.picture(PreviewBrowserErrand(phase), "browser-\(name)")
            try Self.picture(PreviewBrowserErrand(phase), "browser-\(name)-dark", .dark)
        }
    }

    @Test func aLongAddressAListOfStepsAndASmallWindowAreDrawn() throws {
        let long = PreviewBrowserErrand(.asking)
        long.site = "a-very-long-name-that-goes-on-and-on.bookings.restaurants.trattoria-lume.example"
        long.isSecure = false
        long.steps = (1...22).map { BrowserStep(id: $0, text: "Step number \($0), which says a little more than fits on one line", state: $0 == 22 ? .waiting : .done) }
        try Self.picture(long, "browser-long", size: BrowserWindowMetrics.minimumSize)
        let opening = PreviewBrowserErrand(.working)
        (opening.pageView, opening.site, opening.path, opening.marks) = (nil, nil, "", [])
        try Self.picture(opening, "browser-opening")
    }

    // MARK: Whose turn it is

    @Test func theHeaderOffersOnlyWhatThePhaseAllows() {
        #expect(BrowserWindowAction.shown(in: .working).map(\.title) == ["Take over", "Stop"])
        #expect(BrowserWindowAction.shown(in: .asking) == BrowserWindowAction.shown(in: .working))
        #expect(BrowserWindowAction.shown(in: .personHasPage).map(\.title) == ["Stop", "Hand back"])
        #expect(BrowserWindowAction.shown(in: .finished).isEmpty && BrowserWindowAction.shown(in: .stopped).isEmpty)
        // One button stands out, whatever is shown.
        for phase in [BrowserPhase.working, .asking, .personHasPage] {
            #expect(BrowserWindowAction.shown(in: phase).filter { $0.isPrimary(in: phase) }.count == 1)
        }
    }

    /// A page that can hold the keyboard and counts what reaches it.
    final class CountingPage: NSView {
        let field = NSTextField(frame: CGRect(x: 20, y: 20, width: 200, height: 24))
        var scrolls = 0, shortcuts = 0
        override init(frame: NSRect) { super.init(frame: frame); addSubview(field) }
        required init?(coder: NSCoder) { nil }
        override func scrollWheel(with event: NSEvent) { scrolls += 1 }
        override func performKeyEquivalent(with event: NSEvent) -> Bool { shortcuts += 1; return true }
    }

    /// While Mference has the page the person can scroll it, and neither a
    /// click nor a key reaches it.
    @Test func aPageThePersonDoesNotHaveTakesNoClicksAndNoKeys() throws {
        let page = CountingPage(frame: CGRect(x: 0, y: 0, width: 400, height: 300)), container = BrowserPageContainer(frame: page.frame)
        let window = NSWindow(contentRect: page.frame, styleMask: [.titled], backing: .buffered, defer: false)
        window.isReleasedWhenClosed = false
        window.contentView?.addSubview(container)
        defer { window.close() }
        container.show(page)
        var blocked = 0
        container.lid.onPress = { blocked += 1 }
        let inField = CGPoint(x: 40, y: 30)
        func press(_ type: NSEvent.EventType) throws -> NSEvent {
            try #require(NSEvent.mouseEvent(with: type, location: inField, modifierFlags: [], timestamp: 0, windowNumber: window.windowNumber, context: nil, eventNumber: 0, clickCount: 1, pressure: 1))
        }

        #expect(container.hitTest(inField) === container.lid)
        container.lid.mouseDown(with: try press(.leftMouseDown))
        container.lid.rightMouseDown(with: try press(.rightMouseDown))
        #expect(blocked == 2)
        window.makeFirstResponder(page.field)
        #expect((window.firstResponder as? NSView)?.isDescendant(of: page) != true, "Tab cannot get in either")
        let wheel = try #require(CGEvent(scrollWheelEvent2Source: nil, units: .pixel, wheelCount: 1, wheel1: -20, wheel2: 0, wheel3: 0).flatMap(NSEvent.init(cgEvent:)))
        container.lid.scrollWheel(with: wheel)
        #expect(page.scrolls == 1)
        let shortcut = try #require(NSEvent.keyEvent(with: .keyDown, location: .zero, modifierFlags: .command, timestamp: 0, windowNumber: window.windowNumber, context: nil,
                                                     characters: "a", charactersIgnoringModifiers: "a", isARepeat: false, keyCode: 0))
        #expect(!container.performKeyEquivalent(with: shortcut) && page.shortcuts == 0)

        container.isLocked = false
        #expect(container.hitTest(inField)?.isDescendant(of: page) == true)
        #expect(container.performKeyEquivalent(with: shortcut) && page.shortcuts == 1)
        window.makeFirstResponder(page.field)
        #expect((window.firstResponder as? NSView)?.isDescendant(of: page) == true, "the person has the page")
        // Handing back takes the keyboard out of the field they were in.
        container.isLocked = true
        #expect((window.firstResponder as? NSView)?.isDescendant(of: page) != true)
    }

    /// What a drop, VoiceOver or a scroll the page has no use for would do.
    @Test func aLockedPageTakesNoDropAndNoPressWithoutAClick() throws {
        let page = NSView(frame: CGRect(x: 0, y: 0, width: 400, height: 300)), container = BrowserPageContainer(frame: page.frame)
        page.registerForDraggedTypes([.fileURL, .init("org.example.own-kind")])
        container.show(page)
        #expect(container.subviews == [page, container.lid], "the lid is on top")
        #expect(container.lid.registeredDraggedTypes.contains(.init("org.example.own-kind")))
        #expect(container.isAccessibilityElement() && container.accessibilityChildren()?.isEmpty == true)
        let wheel = try #require(CGEvent(scrollWheelEvent2Source: nil, units: .pixel, wheelCount: 1, wheel1: -20, wheel2: 0, wheel3: 0).flatMap(NSEvent.init(cgEvent:)))
        container.lid.scrollWheel(with: wheel) // Ends: the page passes it up, not back.

        container.isLocked = false
        #expect(container.subviews == [page] && !container.isAccessibilityElement())
        container.isLocked = true
        #expect(container.subviews == [page, container.lid])
    }

    /// Not only the press: the page must not see the end of a click either, or
    /// a menu that acts on the release is chosen. Real events, because AppKit
    /// gives what a view leaves alone to the view below it.
    @Test func aLockedPageSeesNoPartOfAClick() throws {
        final class ListeningPage: NSView {
            var heard: Set<NSEvent.EventType> = []
            override func acceptsFirstMouse(for event: NSEvent?) -> Bool { true }
            private func hear(_ event: NSEvent) { heard.insert(event.type) }
            override func mouseDown(with event: NSEvent) { hear(event) }
            override func mouseDragged(with event: NSEvent) { hear(event) }
            override func mouseUp(with event: NSEvent) { hear(event) }
            override func rightMouseDown(with event: NSEvent) { hear(event) }
            override func rightMouseDragged(with event: NSEvent) { hear(event) }
            override func rightMouseUp(with event: NSEvent) { hear(event) }
            override func otherMouseDown(with event: NSEvent) { hear(event) }
            override func otherMouseDragged(with event: NSEvent) { hear(event) }
            override func otherMouseUp(with event: NSEvent) { hear(event) }
        }
        let click: [NSEvent.EventType] = [.leftMouseDown, .leftMouseDragged, .leftMouseUp, .rightMouseDown, .rightMouseDragged, .rightMouseUp,
                                          .otherMouseDown, .otherMouseDragged, .otherMouseUp]
        let page = ListeningPage(frame: CGRect(x: 0, y: 0, width: 400, height: 300)), container = BrowserPageContainer(frame: page.frame)
        let window = NSWindow(contentRect: page.frame, styleMask: [.titled], backing: .buffered, defer: false)
        window.isReleasedWhenClosed = false
        window.contentView?.addSubview(container)
        container.show(page)
        // Events go only to a window that is in front; nobody sees this one.
        window.alphaValue = 0
        window.orderFront(nil)
        defer { window.close() }
        for isLocked in [true, false] {
            container.isLocked = isLocked
            for type in click {
                window.sendEvent(try #require(NSEvent.mouseEvent(with: type, location: CGPoint(x: 100, y: 100), modifierFlags: [], timestamp: ProcessInfo.processInfo.systemUptime,
                                                                 windowNumber: window.windowNumber, context: nil, eventNumber: 0, clickCount: 1, pressure: 1)))
            }
            #expect(page.heard == (isLocked ? [] : Set(click)))
        }
    }

    // MARK: The window

    /// An errand whose end closes the window before it says so.
    @Test func anErrandThatClosesTheWindowIsStoppedOnce() {
        final class Closing: BrowserWindowModel {
            var pageView: NSView?, site: String?, path = "", isSecure = true, canGoBack = false, title = "", detail: String?
            var steps: [BrowserStep] = [], marks: [BrowserMark] = [], phase = BrowserPhase.working
            var stops = 0, onStop: () -> Void = {}
            nonisolated func access<M>(_: KeyPath<Closing, M>) {}
            func goBack() {}
            func takeOver() {}
            func handBack() {}
            func stop() { stops += 1; if stops < 5 { onStop() }; phase = .stopped }
        }
        let old = Closing(), next = PreviewBrowserErrand(.working), browser = BrowserWindow(show: { _ in })
        old.onStop = { browser.close() }
        browser.present(old) { EmptyView() }
        browser.present(next) { EmptyView() }
        #expect(old.stops == 1 && next.pressed.isEmpty && browser.window != nil)
        browser.close()
    }

    @Test func takeoverCancelsOnlyTheBrowserQuestionInThatChat() async throws {
        let browser = BrowserWindow(show: { _ in }), agent = BrowserAgent(folder: .temporaryDirectory)
        let chat = UUID(), approvals = ToolApprovals()
        browser.connect(agent: agent, approvals: approvals)
        func make(_ plugin: String, _ id: UUID) -> ToolApprovalRequest {
            ToolApprovalRequest(conversation: id, toolName: "send", pluginID: plugin, effect: .sends,
                                presentation: ToolPresentation(title: "Send", summary: "One item"), mayAllowForChat: false)
        }
        let requests = [make("browser", chat), make("mail-tools", chat), make("browser", UUID())]
        let tasks = requests.map { item in Task { await approvals.ask(item) } }
        defer { tasks.forEach { $0.cancel() } }
        let end = ContinuousClock.now + .seconds(2)
        while approvals.pending.count != 3 && ContinuousClock.now < end { await Task.yield() }
        try #require(approvals.pending.count == 3)
        agent.withdrawQuestion(chat)
        #expect(Set(approvals.pending.map(\.id)) == Set(requests.dropFirst().map(\.id)))
        #expect(await tasks[0].value == .cancelled)
    }

    @Test func closingTheWindowEndsTheErrand() throws {
        for (phase, ends) in [(BrowserPhase.working, true), (.asking, true), (.personHasPage, true), (.finished, false), (.stopped, false)] {
            let errand = PreviewBrowserErrand(phase), browser = BrowserWindow(show: { _ in })
            var closed = 0
            browser.onClose = { closed += 1 }
            browser.present(errand) { EmptyView() }
            try #require(browser.window).close()
            #expect(errand.pressed == (ends ? ["stop"] : []), "\(phase)")
            #expect(browser.window == nil && closed == 1)
        }
    }

    @Test func theNextErrandUsesTheSameWindowAndEndsTheOneBefore() {
        let first = PreviewBrowserErrand(.working), second = PreviewBrowserErrand(.working), browser = BrowserWindow(show: { _ in })
        browser.present(first) { EmptyView() }
        let window = browser.window
        browser.present(first) { EmptyView() }
        #expect(first.pressed.isEmpty, "shown again, not ended")
        browser.present(second) { EmptyView() }
        #expect(browser.window === window)
        #expect(first.pressed == ["stop"])
        #expect(second.pressed.isEmpty)
        browser.close()
        #expect(second.pressed == ["stop"])
    }

    /// The app is locked: no page shows, also not one opened meanwhile.
    @Test func aLockedAppShowsNoPage() throws {
        var shown = 0
        let errand = PreviewBrowserErrand(.working), browser = BrowserWindow(show: { _ in shown += 1 })
        browser.setHidden(true)
        browser.present(errand) { EmptyView() }
        #expect(shown == 0)
        browser.setHidden(false)
        #expect(shown == 1 && errand.pressed.isEmpty)
        browser.setHidden(true)
        #expect(browser.window?.isVisible == false && errand.pressed.isEmpty, "hidden, not ended")
        browser.close()
        browser.setHidden(false)
        #expect(shown == 1 && errand.pressed == ["stop"])
    }

    /// The list of a long errand must not lie over Take over and Stop. Only the
    /// real window shows it: its title bar is where a scroll view grows into.
    @Test func aLongErrandLeavesTheHeaderFree() throws {
        for count in [3, 60] {
            let errand = PreviewBrowserErrand(.working), browser = BrowserWindow(show: { _ in })
            errand.steps = (1...count).map { BrowserStep(id: $0, text: "Step number \($0)", state: .done) }
            browser.present(errand) { EmptyView() }
            defer { browser.close() }
            let content = try #require(browser.window?.contentView)
            content.layoutSubtreeIfNeeded()
            RunLoop.main.run(until: Date().addingTimeInterval(0.1))
            content.layoutSubtreeIfNeeded()
            let lists = scrollViews(in: content)
            #expect(lists.isEmpty == (count == 3), "\(count) steps")
            let header = content.bounds.height - BrowserWindowMetrics.headerHeight
            for list in lists { #expect(list.convert(list.bounds, to: nil).maxY <= header, "\(count) steps") }
            // Where Stop is.
            let hit = try #require(content.superview?.hitTest(CGPoint(x: content.bounds.width - 60, y: header + BrowserWindowMetrics.headerHeight / 2)))
            #expect(!lists.contains { hit.isDescendant(of: $0) }, "\(count) steps")
        }
    }

    private func scrollViews(in view: NSView) -> [NSView] {
        (view is NSScrollView ? [view] : []) + view.subviews.flatMap(scrollViews)
    }

    final class RecordingWindow: NSWindow {
        var calls: [String] = []
        override func orderFront(_ sender: Any?) { calls.append("front") }
        override func makeKey() { calls.append("key") }
        override func makeKeyAndOrderFront(_ sender: Any?) { calls.append("key and front") }
    }

    /// The person may be typing in the chat when an errand opens its window.
    @Test func theWindowComesForwardWithoutTheKeyboard() {
        let window = RecordingWindow(contentRect: .zero, styleMask: [.titled], backing: .buffered, defer: true)
        window.isReleasedWhenClosed = false
        BrowserWindow.comeForward(window)
        #expect(window.calls == ["front"])
    }
}
