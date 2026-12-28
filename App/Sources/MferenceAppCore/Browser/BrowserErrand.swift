import AppKit
import Observation
import WebKit

/// One chat's open browser: carries out the calls and tells what came of
/// them. Everything a page sends after Mference acted on it waits in `sends`,
/// and every move goes through `guardian`.
///
/// Whose turn it is decides everything else. While the person has the page a
/// call waits, and nothing of the page is read; what they did there is not
/// told, only the page as it is when they hand it back. So each call notes the
/// turn it began in, and compares after everything it waits for.
@MainActor @Observable
final class BrowserErrand: BrowserWindowModel {
    let chat: UUID?
    @ObservationIgnored let webView: BrowserWebView
    private(set) var phase = BrowserPhase.working { didSet { webView.isPersons = phase.isPersonsPage } }
    private(set) var title = "Browsing"
    let detail: String? = nil
    private(set) var steps: [BrowserStep] = []
    private(set) var marks: [BrowserMark] = []
    @ObservationIgnored private var moving: Task<Void, Never>?
    @ObservationIgnored private var current: Int?
    @ObservationIgnored private var canAct = false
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
    private let sends = BrowserSendGuard()
    private var permits: BrowserPermit { sends.permit }
    /// How many sends had passed when the call that runs now began; nil between calls.
    @ObservationIgnored private var passedBefore: Int?
    private let reader = BrowserPageReader()
    private var held: [Int: BrowserSend] = [:]
    /// What the page wanted to send since the last action held a secret.
    private var refusedSecret: BrowserControl.Secret?
    private static let longestWaitForSend = Duration.seconds(4)
    private let pages: BrowserPages
    /// How long a page gets before it is first read, and between two looks at
    /// one that may still be filling itself in.
    private static let settleTime = Duration.milliseconds(400)
    private static let longestLoad = Duration.seconds(20), longestSettling = Duration.seconds(6)

    init(chat: UUID?, rule: BrowserAddressRule, store: WKWebsiteDataStore, rules: WKContentRuleListStore, pages: BrowserPages) async throws {
        (self.chat, self.pages) = (chat, pages)
        guardian = BrowserNavigationGuard(rule: rule, sends: sends)
        let configuration = WKWebViewConfiguration()
        configuration.websiteDataStore = store
        // Its own name, and no other browser's.
        configuration.applicationNameForUserAgent = "Mference"
        // Keep WebKit responsive while its window is covered.
        configuration.preferences.inactiveSchedulingPolicy = .none
        configuration.mediaTypesRequiringUserActionForPlayback = .all
        BrowserPageReader.install(in: configuration.userContentController)
        try await sends.install(in: configuration, rules: rules)
        try await guardian.install(in: configuration, rules: rules)
        webView = BrowserWebView(frame: CGRect(x: 0, y: 0, width: 960, height: 774), configuration: configuration)
        (webView.navigationDelegate, webView.uiDelegate) = (guardian, guardian)
        webView.onTouch = { [weak self] in self?.personTouchedPage() }
        configuration.userContentController.add(BrowserTouch { [weak self] in $0 ? self?.personTouchedPage() : self?.pageMoved() }, contentWorld: BrowserScript.world, name: BrowserTouch.name)
        configuration.userContentController.addUserScript(WKUserScript(source: BrowserTouch.source, injectionTime: .atDocumentStart, forMainFrameOnly: false, in: BrowserScript.world))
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
        marks = []
    }

    // MARK: Whose turn it is

    func goBack() {
        guard phase.isPersonsPage else { return }
        personTouchedPage()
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
        let wasSent = hasSent
        finishStep(wasSent ? .done : .failed)
        addStep(wasSent ? "You stopped this. The form was already sent" : "You stopped this", .failed)
        onStop()
    }

    /// The answer is over, and the page is the person's: another answer may
    /// open an address here, but does not read what they left.
    func finish() {
        guard phase.isRunning else { return }
        pages.clear(chat)
        reader.ownWords.removeAll()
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
        moving?.cancel()
        permits.withdraw()
        sends.close()
        guardian.endMoves()
        guardian.closeBoxes()
        webView.stopLoading()
        webView.loadHTMLString("", baseURL: nil)
    }

    private func leave(_ next: BrowserPhase) {
        let wasPersons = phase == .personHasPage
        phase = next
        turns += 1
        marks = []
        moving?.cancel()
        permits.withdraw()
        if !wasPersons { sends.beginAction() }
        held = [:]
        guardian.personHasPage = next.isPersonsPage
        handedOver = nil
        for end in underWay.values { end() }
        var page = pages.page(of: chat)
        page.held = [:]
        page.isOutOfDate = true
        next == .personHasPage ? pages.set(page, of: chat) : pages.clear(chat)
    }

    /// Take over alone must not send a pending form. Only the person's own
    /// interaction releases subsequent requests.
    func personTouchedPage() {
        guard phase.isPersonsPage else { return }
        isTouched = true
        sends.stopHolding()
    }

    private func takeBack() {
        guardian.personHasPage = false
        begin()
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

    func run(_ call: BrowserCall, scope: String?, canAct: Bool = true, progress: @Sendable (ToolProgress) -> Void,
             opened: @Sendable (URL) -> Void = { _ in }) async -> ToolOutcome {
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
        self.canAct = canAct
        let turn = turns
        passedBefore = sends.passedInAll
        defer { passedBefore = nil }
        // With all its windows covered the Mac would let the app doze, and the page with it.
        let awake = ProcessInfo.processInfo.beginActivity(options: .userInitiatedAllowingIdleSystemSleep, reason: "Reading a web page")
        defer { ProcessInfo.processInfo.endActivity(awake) }

        if case .open(_, let goal) = call { title = ToolPresentation.line(goal, limit: 80) }
        let before = webView.url
        addStep(call.words(on: pages.page(of: chat)), .now)
        point(at: call.number)
        // Meant for the page as it was before the person had it. Another page may be opened, but not over what they have just done on this one.
        let isLate = call != .read && (hadToWait || (isOpen ? isTouched : pages.page(of: chat).isOutOfDate))
        let outcome = if isLate {
            await afterwards("The person had the page in between, so this was not done: \(call.words(on: BrowserPage())). This is the page now.", .notDone, since: turn)
        } else {
            await carryOut(call, scope: scope, since: turn, progress: progress)
        }
        if call.number != nil, turn == turns, let now = webView.url, now.absoluteString.withoutFragment != before?.absoluteString.withoutFragment {
            opened(now)
        }
        if phase == .working { finishStep(outcome.hasFailed ? .failed : .done) }
        return outcome
    }

    /// Something the person allowed left, or is on its way, in the call that runs now.
    private var hasSent: Bool { passedBefore.map { sends.passedInAll > $0 } ?? false }

    /// How a call ends that lost the page. What has left is told first: "nothing was done" would have it sent twice.
    private var over: ToolOutcome {
        let why = switch phase {
        case .personHasPage: "The person still has the page. Ask them to press Hand back when they are done."
        case .stopped: "The person stopped the browser. Do not open it again unless they ask."
        case .working, .asking, .finished: hasSent ? "Then the answer ended." : "The answer is over, so nothing was done."
        }
        guard hasSent else { return Self.failed(why) }
        return ToolOutcome(content: "What the person allowed was sent; what the site made of it was not read. Do not send it again. \(why)", madeProgress: true)
    }

    private func carryOut(_ call: BrowserCall, scope: String?, since turn: Int, progress: @Sendable (ToolProgress) -> Void) async -> ToolOutcome {
        switch call {
        case .open(let url, _): return await open(url, scope: scope, since: turn, progress: progress)
        case .read: return await afterwards(nil, .looked, since: turn)
        case .back, .scroll, .click, .type, .select, .submit: break
        }
        // The page may have moved since the call was allowed.
        let page = pages.page(of: chat)
        guard let site = BrowserSite.allowed(by: guardian.page), site == page.site,
              site == BrowserSite.allowed(by: webView.url), scope == nil || scope == site else {
            return await afterwards("The page is on another site now, so nothing was done.", .notDone, since: turn)
        }
        if let problem = call.problem(on: page, rule: guardian.rule) { return Self.failed(problem) }
        if call.number != nil {
            guard canAct else { return Self.failed("This browser is read only.") }
            do {
                switch call {
                case .click(let number): return try await act(.click(number), since: turn)
                case .type(let number, let text): return try await act(.type(number, text), since: turn)
                case .select(let number, let choice): return try await act(.choose(number, choice), since: turn)
                case .submit(let number, _): return try await submit(number, on: page, since: turn)
                default: return Self.failed("Unknown browser action.")
                }
            } catch {
                if turn != turns { return await afterTheirTurn("It is not known whether this was done.", .notDone) }
                return Self.failed((error as? BrowserPageError)?.message ?? "The page could not be used.")
            }
        }
        begin()
        if case .scroll(let direction) = call {
            let view = webView
            guard let result = try? await waiting({ try await BrowserPageActions.run(.scroll(direction), in: view) }) else {
                return turn == turns ? Self.failed("The page could not be scrolled. It may be busy, or still moving.") : await afterTheirTurn("The page was not scrolled.", .notDone)
            }
            guard result.result != .done else { return await afterwards(nil, .done, since: turn) }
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
        begin()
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

    /// Does one thing on the page, if it is still the page and the turn it was meant for.
    /// - Parameter content: what the person allowed to be sent.
    private func act(_ action: BrowserAction, allowing content: BrowserFormContent? = nil, since turn: Int) async throws -> ToolOutcome {
        let before = webView.url, permit = permits.give()
        defer { permits.withdraw(permit) }
        begin()
        if let content { sends.expect(content) }
        defer { sends.expect(nil) }
        let outcome = try await BrowserPageActions.run(action, check: content == nil ? .control : .send, permit: permit, in: webView)
        if outcome.result == .done, turn == turns {
            switch action {
            case .type(_, let text), .choose(_, let text):
                if !text.isEmpty { reader.ownWords.append(text) }
            default: break
            }
        }
        let ending: Ending = switch outcome.result {
        case .done: .done
        case .unchanged: .looked
        default: .notDone
        }
        let isPressed = ending == .done && outcome.missing == nil
        if turn == turns, isPressed, let content { await waitForSend(of: content, from: before, since: turn) }
        // The yes ends here, whatever came of it: what is told next must stay true, so nothing may leave on it later.
        sends.expect(nil)
        guard turn == turns else {
            if content != nil, isPressed, !hasSent { return await afterTheirTurn("It was pressed, but nothing had been sent when the person took the page.", .notDone) }
            return await afterTheirTurn(outcome.words, ending == .notDone ? .notDone : .looked)
        }
        let isGone = sends.passedCount > 0 || webView.url?.absoluteString.withoutFragment != before?.absoluteString.withoutFragment
        let mustSend = isPressed && content?.isSubmit == true && content?.method == "POST"
        let result = await afterwards(isPressed && content != nil && !isGone ? "It was pressed. Nothing was sent so far." : outcome.words, ending, since: turn)
        guard case .click = action, turn == turns, let reason = whyNothingCame(of: outcome, wasAllowed: isPressed && content != nil, mustSend: mustSend, from: before) else { return result }
        var told = result.failing(reason)
        // The model reads the reason too, not only the person.
        if !told.content.contains(reason) { told.content = reason + "\n\n" + told.content }
        return told
    }

    /// The person has read what `page` says would be sent, and allowed it.
    private func submit(_ number: Int, on page: BrowserPage, since turn: Int) async throws -> ToolOutcome {
        if let send = page.held[number] {
            guard sends.answer(send.id, approved: true) else { return await afterwards("The page no longer waits to send that. Nothing was sent.", .notDone, since: turn) }
            return await afterwards("The page was allowed to send it.", .done, since: turn)
        }
        let kind = page.control(number)?.kind, isPress = kind?.isPressed == true
        if kind == .field { return Self.failed("That is a field, so nothing was sent. Use the number of the button that sends the form.") }
        let result = try await act(.click(number), allowing: isPress ? page.forms[number] : nil, since: turn)
        // It holds something the person has not read, so it asks again.
        return !isPress || held.isEmpty || sends.passedCount > 0 ? result : result.failing("The page wants to send something else than what was shown. Nothing was sent yet.")
    }

    /// Some pages check a form for a while before they send it, or count the
    /// press first. So something else that waits does not end this, only the
    /// form itself, also when it holds more than was shown.
    private func waitForSend(of content: BrowserFormContent, from before: URL?, since turn: Int) async {
        let clock = ContinuousClock(), end = clock.now + Self.longestWaitForSend
        func isForm(_ send: BrowserSend) -> Bool {
            send.address.withoutFragment == content.address?.withoutFragment || content.isRecognized(in: BrowserBody.values(in: send.body) ?? [])
        }
        while turn == turns, sends.passedCount == 0, !sends.waiting.contains(where: isForm), !sends.dropped.contains(where: isForm), guardian.stopped.isEmpty,
              webView.url?.absoluteString.withoutFragment == before?.absoluteString.withoutFragment, clock.now < end, !Task.isCancelled {
            try? await Task.sleep(for: .milliseconds(50))
        }
    }

    /// Why a press that the page took still led nowhere, or nil. A form that
    /// was sent and then stopped on its way to another site did lead somewhere:
    /// saying otherwise would have it sent twice.
    private func whyNothingCame(of outcome: BrowserActionOutcome, wasAllowed: Bool, mustSend: Bool, from before: URL?) -> String? {
        guard sends.passedCount == 0, webView.url == before else { return nil }
        if let refusedSecret { return Self.refused(refusedSecret) }
        if outcome.missing != nil { return outcome.words }
        if let stopped = guardian.stopped.first(where: { if case .said = $0 { false } else { true } }) { return stopped.message }
        if wasAllowed, held.isEmpty, sends.dropped.contains(where: { $0.route == .request || $0.route == .form }) {
            return "The page tried to send this to another site, or in a way Mference cannot show. It was not sent. \(BrowserCall.askThem)"
        }
        return mustSend && held.isEmpty ? "The page did not send the form. Look at the reading before you try again." : nil
    }

    private func begin() {
        guardian.beginAction()
        sends.beginAction()
        (held, refusedSecret) = ([:], nil)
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
        moving?.cancel()
        moving = nil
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
            var page = BrowserPage(site: site, reading: reading)
            if canAct {
                guard site == BrowserSite.allowed(by: webView.url) else { throw BrowserPageError.moving }
                page.forms = try await BrowserFormContent.read(pressing: reading.controls.map(\.number), in: webView)
                guard turn == turns else { return await afterTheirTurn(note, .looked) }
                try await numberWhatWaits()
                guard turn == turns else { return await afterTheirTurn(note, .looked) }
                page.held = held
                lines += held.sorted { $0.key < $1.key }.map { number, send in
                    "The page waits to send something to \(send.outbound.destination). browser_submit with number \(number) shows it to the person and lets it through."
                }
                if let refusedSecret { lines.append(Self.refused(refusedSecret)) }
                if sends.droppedCount > 0 { lines.append("The page also tried to send \(sends.droppedCount) other things; they were not sent.") }
                await showMarks(reading.controls.map(\.number), turn: turn)
                guard turn == turns else { return await afterTheirTurn(note, .looked) }
                guard site == BrowserSite.allowed(by: webView.url) else { throw BrowserPageError.moving }
            }
            isTouched = false
            var outcome = ToolOutcome(content: (lines + [canAct ? reading.forModel : reading.forLookingUp]).joined(separator: "\n\n"),
                                      madeProgress: (didAct && canAct) || (before.reading.map { !$0.saysTheSame(as: reading) } ?? true))
            if guardian.saidBy.isSubset(of: [site]) { outcome.readAt = site }
            pages.set(page, of: chat)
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
        while webView.isLoading, sends.waiting.isEmpty, turn == turns, ContinuousClock.now < end, !Task.isCancelled { try? await Task.sleep(for: .milliseconds(100)) }
    }

    /// Many pages fetch what they show after they have loaded. So a page that
    /// has just been opened or moved is read until two looks agree.
    private func settledReading(didAct: Bool, since turn: Int) async throws -> BrowserPageReading {
        let end = ContinuousClock.now + Self.longestSettling
        var last: BrowserPageReading?
        while true {
            let look: Result<BrowserPageReading, any Error>
            do { look = .success(try await waiting { [reader, webView] in try await reader.read(webView) }) } catch { look = .failure(error) }
            guard didAct, !canAct, turn == turns, ContinuousClock.now < end, !Task.isCancelled else { return try look.get() }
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

    /// Gives each waiting send a number the model can use, but for one that
    /// carries a secret: nobody is asked about that, and it is refused.
    private func numberWhatWaits() async throws {
        for send in sends.waiting where !held.values.contains(where: { $0.id == send.id }) {
            if send.charactersLeftOut > 0 {
                sends.answer(send.id, approved: false)
                continue
            }
            if let secret = try await BrowserFormContent.secret(in: send, on: webView) {
                sends.answer(send.id, approved: false)
                refusedSecret = secret
            } else {
                held[reader.takeNumber()] = send
            }
        }
        held = held.filter { entry in sends.waiting.contains { $0.id == entry.value.id } }
    }

    private static func refused(_ secret: BrowserControl.Secret) -> String {
        "The page wanted to send a \(secret.word). It was not sent, as only the person sends that. \(BrowserCall.askThem)"
    }

    /// The control a question or a call is about.
    func point(at number: Int?) { for index in marks.indices { marks[index].isCurrent = marks[index].number == number } }

    /// The person scrolled, or made the window larger: the numbers go away and
    /// come back in their new places.
    private func pageMoved() {
        guard !phase.isPersonsPage, !marks.isEmpty || moving != nil else { return }
        let turn = turns
        current = marks.first(where: \.isCurrent)?.number ?? current
        marks = []
        moving?.cancel()
        moving = Task {
            try? await Task.sleep(for: .milliseconds(200))
            guard !Task.isCancelled, turn == turns else { return }
            await showMarks(pages.page(of: chat).reading?.controls.map(\.number) ?? [], turn: turn)
            point(at: current)
            (moving, current) = (nil, nil)
        }
    }

    /// Puts the numbers beside their controls. A page that does not answer has none.
    private func showMarks(_ numbers: [Int], turn: Int) async {
        guard let json = try? await BrowserScript.run(BrowserMarkScript.source, arguments: ["numbers": numbers], in: webView, limit: .seconds(2)),
              let places = try? JSONDecoder().decode([[Double]].self, from: Data(json.utf8)), turn == turns else { return }
        marks = places.filter { $0.count == 3 }.map { BrowserMark(number: Int($0[0]), corner: CGPoint(x: $0[1], y: $0[2])) }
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

/// Hears that the person themself pressed or typed on the page, and that the
/// page scrolled or changed its size. Mference's own presses are not trusted
/// events, so they never count, nor does anything a page can cause: it can
/// make a trusted "click", but none of these. VoiceOver presses with the mouse
/// event.
private final class BrowserTouch: NSObject, WKScriptMessageHandler {
    static let name = "mferenceTouch"
    static let source = """
        for (const kind of ['pointerdown', 'mousedown', 'keydown']) addEventListener(kind, event => {
          if (event.isTrusted) webkit.messageHandlers.\(name).postMessage(true);
        }, { capture: true, passive: true });
        let told = 0;
        for (const kind of ['scroll', 'resize']) addEventListener(kind, () => {
          if (Date.now() - told > 100) { told = Date.now(); webkit.messageHandlers.\(name).postMessage(false); }
        }, { capture: true, passive: true });
        """
    private let heard: @MainActor (_ isPress: Bool) -> Void

    init(heard: @escaping @MainActor (Bool) -> Void) { self.heard = heard }
    func userContentController(_ controller: WKUserContentController, didReceive message: WKScriptMessage) { heard(message.body as? Bool == true) }
}

extension BrowserCall {
    /// One line for the person: what is done, never what was typed.
    func words(on page: BrowserPage) -> String {
        let name = number.flatMap(page.control)?.name ?? ""
        return switch self {
        case .open(let url, _): "Open \(BrowserSite.name(of: url) ?? "a page")"
        case .read: "Read the page"
        case .scroll: "Scroll the page"
        case .back: "Go back"
        case .click: name.isEmpty ? "Press a button" : "Press “\(name)”"
        case .type: name.isEmpty ? "Fill in a field" : "Fill in “\(name)”"
        case .select: name.isEmpty ? "Choose from a menu" : "Choose “\(name)”"
        case .submit: name.isEmpty ? "Send what the page waits to send" : "Press “\(name)”"
        }
    }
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

extension BrowserControl.Kind {
    /// Pressing it can send a form.
    var isPressed: Bool { self == .button || self == .link || self == .clickable || self == .menuItem }
}

extension BrowserActionOutcome {
    /// For the model: what the page shows, never more than that.
    var words: String {
        switch result {
        case .done: missing.map { "The page did not send the form: the field \(Self.quoted($0)) is empty, or not filled in as the page wants it." }
            ?? value.map { "It now holds \(Self.quoted($0))." } ?? "Done; the reading below shows what the page made of it."
        case .unchanged: "Nothing changed: the page already was that way."
        case .gone: "That control is no longer on the page."
        case .covered: "Something on the page is in front of that control."
        case .disabled: "That control cannot be used now."
        case .changed: "That control, or what it would send, changed after it was read, so it was not pressed."
        case .withdrawn: "This was not done: the page was no longer Mference's to use."
        case .notOneLine: "Only one line can be typed."
        case .needsPerson: "Only the person enters \(secret.map { "a \($0.word)" } ?? "that"). \(BrowserCall.askThem)"
        case .notAField: "That is not a field to type in."
        case .notAMenu: "That is not a menu."
        case .noSuchChoice: "The menu has no such choice." + (choices.map { " It has: " + $0.map(Self.quoted).joined(separator: ", ") } ?? "")
        case .tooLong: "The field takes at most \(limit.map(String.init) ?? "fewer") characters."
        case .wrongFormat: "The field does not take that format\(type.map { " (\($0))" } ?? "")."
        case .notTaken: "The page did not keep what was typed."
        }
    }

    /// The page's own words outside its fenced text: on one line, and unable
    /// to end their own quotation marks.
    static func quoted(_ text: String) -> String {
        "“" + WebToolbox.neutralize(ToolPresentation.line(text.replacing(/[“”"]/, with: "'"), limit: 200)) + "”"
    }
}
