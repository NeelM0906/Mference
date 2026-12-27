import AppKit
import Observation
import WebKit

/// One chat's open browser: opens, reads, scrolls and goes back, and tells
/// what came of it. It has no way to press, fill in, choose or send anything
/// on a page. Where the page may go is `guardian`'s to say.
///
/// Whose turn it is decides everything else. While the person has the page a
/// call waits, and nothing of the page is read; what they did there is not
/// told, only the page as it is when they hand it back. So each call notes the
/// turn it began in, and compares after everything it waits for.
@MainActor @Observable
final class BrowserErrand: BrowserWindowModel {
    let chat: UUID?
    @ObservationIgnored let webView: BrowserWebView
    private(set) var phase = BrowserPhase.working {
        didSet { (webView.isPersons, guardian.personHasPage) = (phase.isPersonsPage, phase.isPersonsPage) }
    }
    private(set) var title = "Browsing"
    let detail: String? = nil
    private(set) var steps: [BrowserStep] = []
    /// Numbers are for pressing, which this browser does not do.
    let marks: [BrowserMark] = []
    private(set) var pageView: NSView?
    private(set) var site: String?
    private(set) var path = ""
    private(set) var isSecure = false
    private(set) var canGoBack = false
    /// Stop was pressed or the window closed: the answer ends too.
    @ObservationIgnored var onStop: () -> Void = {}
    /// A question about the page is out of date.
    @ObservationIgnored var onTakeOver: () -> Void = {}
    @ObservationIgnored private var watches: [NSKeyValueObservation] = []
    /// Counts the turns, so a call can tell that the person's lay in between.
    @ObservationIgnored private var turns = 0
    /// The person pressed or typed on the page since it was last read.
    @ObservationIgnored private var isTouched = false
    @ObservationIgnored private var isClosed = false
    /// The answer ended while the person had the page. It stays theirs until they hand it back.
    @ObservationIgnored private var isAnswerOver = false
    /// The site of the page the person handed back: that page may be read,
    /// also where `browser_open` was never allowed to go.
    @ObservationIgnored private var handedOver: String?
    /// `guardian.pageCount` of a page the person left without handing it back. Nothing of that page is told, whatever becomes of the next one.
    @ObservationIgnored private var leftPage: Int?
    /// Where the pages begin that Mference may go back to: those before are from the person's turn, or from before it.
    @ObservationIgnored private var firstOwnPage = 0
    /// What the call under way waits for. The end of its turn ends it.
    @ObservationIgnored private var underWay: [UUID: @MainActor () -> Void] = [:]
    @ObservationIgnored let guardian: BrowserNavigationGuard
    private let reader = BrowserPageReader()
    private let pages: BrowserPages
    /// How long a page gets before it is first read, and between two looks at
    /// one that may still be filling itself in.
    private static let settleTime = Duration.milliseconds(400)
    private static let longestLoad = Duration.seconds(20), longestSettling = Duration.seconds(6)

    init(chat: UUID?, rule: BrowserAddressRule, store: WKWebsiteDataStore, rules: WKContentRuleListStore, pages: BrowserPages) async throws {
        (self.chat, self.pages) = (chat, pages)
        guardian = BrowserNavigationGuard(rule: rule)
        let configuration = WKWebViewConfiguration()
        configuration.websiteDataStore = store
        // Its own name, and no other browser's.
        configuration.applicationNameForUserAgent = "Mference"
        // An errand goes on while its window is closed or not made yet.
        configuration.preferences.inactiveSchedulingPolicy = .none
        configuration.mediaTypesRequiringUserActionForPlayback = .all
        BrowserPageReader.install(in: configuration.userContentController)
        try await guardian.install(in: configuration, rules: rules)
        webView = BrowserWebView(frame: CGRect(x: 0, y: 0, width: 960, height: 774), configuration: configuration)
        (webView.navigationDelegate, webView.uiDelegate) = (guardian, guardian)
        webView.onTouch = { [weak self] in self?.isTouched = true }
        watches = [
            webView.observe(\.url) { [weak self] _, _ in MainActor.assumeIsolated { self?.addressChanged() } },
            webView.observe(\.canGoBack) { [weak self] view, _ in MainActor.assumeIsolated { self?.canGoBack = view.canGoBack } },
        ]
    }

    private func addressChanged() {
        let url = webView.url
        // What follows a "?" can hold a sign-in token, and says little to a person.
        (site, path, isSecure) = (BrowserSite.name(of: url), url?.path(percentEncoded: false) ?? "", url?.scheme?.lowercased() == "https")
        if path == "/" { path = "" }
        if url != nil { pageView = webView }
    }

    // MARK: Whose turn it is

    func goBack() {
        guard phase.isPersonsPage else { return }
        isTouched = true
        webView.goBack()
    }

    /// From here the page is the person's, and nothing of it is read. A page
    /// that is on its way still comes: they may want to see it.
    func takeOver() {
        guard phase == .working || phase == .asking else { return }
        leave(.personHasPage)
        finishStep(.done)
        addStep("You have the page", .waiting)
        onTakeOver()
    }

    func handBack() {
        guard phase == .personHasPage else { return }
        finishStep(.done, saying: "You handed the page back")
        // Nobody waits for it any more.
        guard !isAnswerOver else { return leave(.finished) }
        takeBack()
        // The page they see, not one still on its way.
        handedOver = BrowserSite.allowed(by: guardian.page)
        (leftPage, firstOwnPage) = (nil, webView.backForwardList.backList.count)
    }

    /// Ends at once: the page stops loading, and no further call does
    /// anything. What the person is doing on the page themself goes on.
    func stop() {
        guard phase.isRunning else { return }
        if phase != .personHasPage {
            guardian.endMoves()
            webView.stopLoading()
        }
        leave(.stopped)
        finishStep(.failed)
        addStep("You stopped this", .failed)
        onStop()
    }

    /// The answer is over, and the page is the person's: another answer may
    /// open an address here, but does not read what they left.
    func finish() {
        guard phase.isRunning else { return }
        pages.clear(chat)
        guard phase != .personHasPage else { return isAnswerOver = true }
        leave(.finished)
        finishStep(.done)
    }

    /// The chat is gone, or its browser is another one now. That is no Stop of
    /// the person's, and nothing of the page may go on, its scripts neither.
    func close() {
        guard !isClosed else { return }
        if phase.isRunning { leave(.stopped) }
        isClosed = true
        (onStop, onTakeOver) = ({}, {})
        pages.clear(chat)
        guardian.endMoves()
        guardian.closeBoxes()
        webView.stopLoading()
        webView.loadHTMLString("", baseURL: nil)
    }

    private func leave(_ next: BrowserPhase) {
        phase = next
        turns += 1
        handedOver = nil
        for end in underWay.values { end() }
        var page = pages.page(of: chat)
        page.isOutOfDate = true
        next == .personHasPage ? pages.set(page, of: chat) : pages.clear(chat)
    }

    private func takeBack() {
        guardian.beginAction()
        phase = .working
    }

    /// A question about this page is on screen, or was answered.
    func isAsking(_ asks: Bool) {
        guard phase == .working || phase == .asking else { return }
        let wasAsking = phase == .asking
        phase = asks ? .asking : .working
        if asks, !wasAsking { addStep("Waiting for you", .waiting) } else if !asks, wasAsking, steps.last?.state == .waiting { steps.removeLast() }
    }

    /// Returns when the person no longer has the page.
    func waitForTurn() async {
        // An answer waits for the page, so Hand back gives it to that one.
        if !Task.isCancelled { isAnswerOver = false }
        while phase == .personHasPage, !Task.isCancelled { try? await Task.sleep(for: .milliseconds(150)) }
    }

    // MARK: Steps

    private func addStep(_ text: String, _ state: BrowserStep.State) {
        steps.append(BrowserStep(id: (steps.last?.id ?? 0) + 1, text: ToolPresentation.line(text, limit: 120), state: state))
    }

    private func finishStep(_ state: BrowserStep.State, saying text: String? = nil) {
        guard let last = steps.last, last.state == .now || last.state == .waiting else { return }
        steps[steps.count - 1].state = state
        if let text { steps[steps.count - 1].text = text }
    }

    // MARK: Calls

    func run(_ call: BrowserCall, scope: String?, progress: @Sendable (ToolProgress) -> Void) async -> ToolOutcome {
        isAsking(false)
        let hadToWait = phase == .personHasPage, isOpen = if case .open = call { true } else { false }
        await waitForTurn()
        // Only a new answer takes the page back, not one that ended while it waited.
        if phase == .finished, !hadToWait, !Task.isCancelled {
            guard isOpen else { return Self.failed(BrowserTools.nothingOpen) }
            if isTouched {
                isTouched = false
                return Self.failed("The person used the page since the last answer, so nothing was opened over it. Ask them whether you may, then call browser_open again.")
            }
            takeBack()
            (leftPage, firstOwnPage) = (guardian.pageCount, webView.backForwardList.backList.count + 1)
        }
        guard phase == .working, !Task.isCancelled else { return over }
        let turn = turns
        // With all its windows covered the Mac would let the app doze, and the page with it.
        let awake = ProcessInfo.processInfo.beginActivity(options: .userInitiatedAllowingIdleSystemSleep, reason: "Reading a web page")
        defer { ProcessInfo.processInfo.endActivity(awake) }

        if case .open(_, let goal) = call { title = ToolPresentation.line(goal, limit: 80) }
        addStep(call.words, .now)
        // Meant for the page as it was before the person had it. Another page may be opened, but not over what they have just done on this one.
        let isLate = call != .read && (hadToWait || (isOpen ? isTouched : pages.page(of: chat).isOutOfDate))
        let outcome = if isLate {
            await afterwards("The person had the page in between, so this was not done: \(call.words). This is the page now.", .notDone, since: turn)
        } else {
            await carryOut(call, scope: scope, since: turn, progress: progress)
        }
        if phase == .working { finishStep(outcome.hasFailed ? .failed : .done) }
        return outcome
    }

    /// How a call ends that lost the page.
    private var over: ToolOutcome {
        let why = switch phase {
        case .personHasPage: "The person still has the page. Ask them to press Hand back when they are done."
        case .stopped: "The person stopped the browser. Do not open it again unless they ask."
        case .working, .asking, .finished: "The answer is over, so nothing was done."
        }
        return Self.failed(why)
    }

    private func carryOut(_ call: BrowserCall, scope: String?, since turn: Int, progress: @Sendable (ToolProgress) -> Void) async -> ToolOutcome {
        switch call {
        case .open(let url, _): return await open(url, scope: scope, since: turn, progress: progress)
        case .read: return await afterwards(nil, .looked, since: turn)
        case .back, .scroll: break
        }
        // The page may have moved since the call was allowed.
        let page = pages.page(of: chat)
        guard let site = BrowserSite.allowed(by: guardian.page), site == page.site, scope == nil || scope == site else {
            return await afterwards("The page is on another site now, so nothing was done.", .notDone, since: turn)
        }
        if let problem = call.problem(on: page, rule: guardian.rule) { return Self.failed(problem) }
        guardian.beginAction()
        if case .scroll(let direction) = call {
            let view = webView
            guard let result = try? await waiting({ try await BrowserScript.run(BrowserScrollScript.source, arguments: ["isUp": direction == .up], in: view) }) else {
                return turn == turns ? Self.failed("The page could not be scrolled. It may be busy, or still moving.") : await afterTheirTurn("The page was not scrolled.", .notDone)
            }
            guard result != "done" else { return await afterwards(nil, .done, since: turn) }
            return await afterwards("The page does not scroll further \(direction.rawValue).", .looked, since: turn)
        }
        guard webView.canGoBack, webView.backForwardList.backList.count > firstOwnPage else { return Self.failed("There is no page before this one.") }
        // A page that changes its view itself goes back without loading another.
        let count = guardian.pageCount, place = webView.backForwardList.currentItem
        guardian.mayGoBack = true
        webView.goBack()
        let outcome = await afterwards(nil, .done, since: turn)
        return turn == turns && guardian.pageCount == count && webView.backForwardList.currentItem === place ? outcome.failing("The page before did not open.") : outcome
    }

    private func open(_ url: URL, scope: String?, since turn: Int, progress: @Sendable (ToolProgress) -> Void) async -> ToolOutcome {
        guard scope == nil || scope == BrowserSite.allowed(by: url) else { return Self.failed("The address changed, so it was not opened.") }
        let rule = guardian.rule
        // A look-up cannot be ended, only no longer waited for.
        do {
            try await waiting { try await rule.check(url) }
        } catch {
            if turn != turns { return await afterTheirTurn("The address was not opened.", .notDone) }
            return (error as? BrowserAddressRule.Refusal).map { Self.failed($0.message) } ?? over
        }
        guard turn == turns else { return await afterTheirTurn("The address was not opened.", .notDone) }

        guardian.allow(url)
        guardian.beginAction()
        progress(.started(.reading([url])))
        let count = guardian.pageCount
        if leftPage != nil { leftPage = count }
        // Another place on the page that is there would keep it as it is, with all that was done on it.
        let isSamePage = url.absoluteString.withoutFragment == guardian.page?.absoluteString.withoutFragment
        webView.load(URLRequest(url: isSamePage ? URL(string: String(url.absoluteString.withoutFragment)) ?? url : url, cachePolicy: .reloadIgnoringLocalCacheData))
        var outcome = await afterwards(nil, .done, since: turn, isOpening: true)
        guard turn == turns else { return outcome }
        if guardian.pageCount == count { return outcome.failing("The page did not open.") }
        if !outcome.hasFailed { outcome.steps = [ChatStep(kind: .readPage, url: webView.url, title: webView.title)] }
        return outcome
    }

    /// Runs `work` until it is done or the turn ends, whatever `work` does then.
    private func waiting<Value: Sendable>(_ work: @escaping @MainActor () async throws -> Value) async throws -> Value {
        try Task.checkCancellation()
        let wait = Wait<Value>(), id = UUID()
        underWay[id] = { wait.end(.failure(CancellationError())) }
        defer { underWay[id] = nil }
        return try await withTaskCancellationHandler {
            try await withCheckedThrowingContinuation { continuation in
                wait.continuation = continuation
                // Cancelled before there was anything to end.
                if Task.isCancelled { return wait.end(.failure(CancellationError())) }
                wait.task = Task {
                    do { wait.end(.success(try await work())) } catch { wait.end(.failure(error)) }
                }
            }
        } onCancel: {
            Task { @MainActor in wait.end(.failure(CancellationError())) }
        }
    }

    /// Whichever comes first: the work's end, the turn's or a cancel.
    @MainActor private final class Wait<Value: Sendable> {
        var continuation: CheckedContinuation<Value, any Error>?
        var task: Task<Void, Never>?

        func end(_ result: Result<Value, any Error>) {
            continuation?.resume(with: result)
            continuation = nil
            task?.cancel()
        }
    }

    // MARK: What came of it

    /// Every way out of a call says which it is; there is no default.
    private enum Ending {
        case done
        /// A look, or the page already was that way.
        case looked
        /// It was asked for and did not happen; the note says why. The chat
        /// must never show it as done, however good the reading after it is.
        case notDone
    }

    /// Waits for the page, reads it and says what happened on the way.
    private func afterwards(_ note: String?, _ ending: Ending, since turn: Int, isOpening: Bool = false) async -> ToolOutcome {
        let outcome = await reading(after: note, didAct: ending == .done, since: turn, isOpening: isOpening)
        return ending == .notDone ? outcome.failing(note ?? "It was not done.") : outcome
    }

    private func reading(after note: String?, didAct: Bool, since turn: Int, isOpening: Bool) async -> ToolOutcome {
        let clock = ContinuousClock(), end = clock.now + Self.longestLoad, count = guardian.pageCount
        if didAct { try? await Task.sleep(for: Self.settleTime) }
        await loading(until: end, since: turn)
        if turn != turns { return await afterTheirTurn(note, .looked) }

        let before = pages.page(of: chat)
        var lines = [note].compactMap(\.self)
        if webView.isLoading, clock.now >= end { lines.append("The page is still loading after 20 seconds. What follows can be only a part.") }
        // Why an address did not open is the first thing to know.
        guard guardian.page != nil else {
            pages.set(BrowserPage(), of: chat)
            return Self.failed((lines + guardian.stopped.map(\.message) + ["No page is open."]).joined(separator: "\n"))
        }
        guard guardian.pageCount != leftPage else {
            return Self.failed((lines + guardian.stopped.map(\.message) + ["The address did not open. What the person left on the page was not read."]).joined(separator: "\n"))
        }
        // An address that fails can leave an empty page behind (seen on macOS 26, not on 27). It is no page of Mference's: what the
        // person left still counts as left.
        func nothingOpen(_ said: [String]) -> ToolOutcome {
            pages.set(BrowserPage(), of: chat)
            return Self.failed((said + [isOpening ? "The page did not open." : "The page is gone.", "No page is open."]).joined(separator: "\n"))
        }
        guard BrowserSite.allowed(by: guardian.page) != nil else { return nothingOpen(lines + guardian.stopped.map(\.message)) }
        if leftPage != nil {
            // The page that was left could still add to the history while the next one was on its way.
            (leftPage, firstOwnPage) = (nil, webView.backForwardList.backList.count)
        }
        do {
            // However a page got there: what stands before Mference's own pages is the person's.
            func isPersons() -> Bool { webView.backForwardList.backList.count < firstOwnPage }
            let reading = try await settledReading(didAct: didAct, since: turn)
            // Taken over while the page was being read: that reading is not told.
            if turn != turns { return await afterTheirTurn(note, .looked) }
            lines += guardian.stopped.map(\.message)
            if isOpening, guardian.pageCount == count { lines.append("The address did not open. What follows is the page from before.") }
            guard !isPersons() else {
                pages.set(BrowserPage(), of: chat)
                return Self.failed("The page went back by itself to one the person had. That was not read. Open the address you need with browser_open.")
            }
            // Told by the page at the moment it was read, not by the address asked for.
            let site = BrowserSite.allowed(by: URL(string: reading.address))
            guard site != nil else { return nothingOpen(lines) }
            guard let site, guardian.allowedSites.contains(site) || site == handedOver else {
                pages.set(BrowserPage(site: site), of: chat)
                return Self.failed((lines + ["The page is on a site nobody asked Mference to read. Call browser_open with the address you need; it asks the person."])
                    .joined(separator: "\n"))
            }
            pages.set(BrowserPage(site: site, reading: reading), of: chat)
            isTouched = false
            var outcome = ToolOutcome(content: (lines + [reading.forLookingUp]).joined(separator: "\n\n"),
                                      madeProgress: before.reading.map { !$0.saysTheSame(as: reading) } ?? true)
            // What this site said may go back to it. With another site's words among it, it is private everywhere.
            if guardian.saidBy.isSubset(of: [site]) { outcome.readAt = site }
            return outcome
        } catch {
            if turn != turns { return await afterTheirTurn(note, .looked) }
            if Task.isCancelled { return over }
            // The page is still there. What is out of date is what was read of it.
            pages.set(BrowserPage(site: BrowserSite.allowed(by: guardian.page)), of: chat)
            return Self.failed((lines + guardian.stopped.map(\.message) + [(error as? BrowserPageError)?.message ?? "The page could not be read."]).joined(separator: "\n"))
        }
    }

    private func loading(until end: ContinuousClock.Instant, since turn: Int) async {
        while webView.isLoading, turn == turns, ContinuousClock.now < end, !Task.isCancelled { try? await Task.sleep(for: .milliseconds(100)) }
    }

    /// Many pages fetch what they show after they have loaded. So a page that
    /// has just been opened or moved is read until two looks agree.
    private func settledReading(didAct: Bool, since turn: Int) async throws -> BrowserPageReading {
        let end = ContinuousClock.now + Self.longestSettling
        var last: BrowserPageReading?
        while true {
            let look: Result<BrowserPageReading, any Error>
            do { look = .success(try await waiting { [reader, webView] in try await reader.read(webView) }) } catch { look = .failure(error) }
            guard didAct, turn == turns, ContinuousClock.now < end, !Task.isCancelled else { return try look.get() }
            if let now = try? look.get() {
                if let last, !(now.text + now.urgent).isEmpty, last.saysTheSame(as: now) { return now }
                last = now
            }
            try? await Task.sleep(for: Self.settleTime)
            await loading(until: end, since: turn)
        }
    }

    private func afterTheirTurn(_ note: String?, _ ending: Ending) async -> ToolOutcome {
        await waitForTurn()
        guard phase == .working, !Task.isCancelled else { return over }
        return await afterwards([note, "Then the person had the page and handed it back. This is the page now."].compactMap(\.self).joined(separator: " "), ending, since: turns)
    }

    nonisolated static func failed(_ message: String) -> ToolOutcome {
        ToolOutcome(content: message, steps: [ChatStep(kind: .failed, detail: message)], madeProgress: false)
    }
}

/// While Mference has the page, Tab passes it by, the pointer opens no menus
/// on it by moving over them, and it takes no drops.
final class BrowserWebView: WKWebView {
    var isPersons = false
    /// The person pressed or typed on the page.
    var onTouch: () -> Void = {}
    override var acceptsFirstResponder: Bool { isPersons && super.acceptsFirstResponder }
    override func mouseDown(with event: NSEvent) {
        if isPersons { onTouch() }
        super.mouseDown(with: event)
    }
    override func keyDown(with event: NSEvent) {
        if isPersons { onTouch() }
        super.keyDown(with: event)
    }
    override func mouseMoved(with event: NSEvent) { if isPersons { super.mouseMoved(with: event) } }
    override func mouseEntered(with event: NSEvent) { if isPersons { super.mouseEntered(with: event) } }
    // A web view takes drops of every kind, also of those the window's lid does not know.
    override func draggingEntered(_ sender: any NSDraggingInfo) -> NSDragOperation { isPersons ? super.draggingEntered(sender) : [] }
    override func draggingUpdated(_ sender: any NSDraggingInfo) -> NSDragOperation { isPersons ? super.draggingUpdated(sender) : [] }
    override func prepareForDragOperation(_ sender: any NSDraggingInfo) -> Bool { isPersons && super.prepareForDragOperation(sender) }
    override func performDragOperation(_ sender: any NSDraggingInfo) -> Bool { isPersons && super.performDragOperation(sender) }
}

extension ToolOutcome {
    fileprivate var hasFailed: Bool { steps.contains { $0.kind == .failed } }

    /// The same answer for the model, and a failed step for the person.
    fileprivate func failing(_ detail: String) -> ToolOutcome {
        var outcome = self
        outcome.steps = [ChatStep(kind: .failed, detail: detail)]
        outcome.madeProgress = false
        return outcome
    }
}
