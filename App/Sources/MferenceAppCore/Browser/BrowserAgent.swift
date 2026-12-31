import Foundation
import Observation
import WebKit

/// The app's one browser. It exists from the start and
/// opens nothing until a chat calls `browser_open`.
///
/// Each chat's browser has a temporary store: cookies, sign-ins and settings
/// are gone when it closes, so there is nothing to clear.
@MainActor @Observable
public final class BrowserAgent {
    public var plugin: any ToolPlugin { BrowserPlugin(agent: self) }
    /// Checked again after WebKit finishes preparing an isolated store.
    @ObservationIgnored public var allowsBrowsing: @MainActor () -> Bool = { true }
    /// The window attaches before loading the first address.
    @ObservationIgnored public var onWindowChange: @MainActor ((any BrowserWindowModel)?, UUID?) -> Void = { _, _ in }
    @ObservationIgnored nonisolated let pages = BrowserPages()
    /// What the window shows; nil until a page is open.
    public var window: (any BrowserWindowModel)? { errand?.pageView == nil ? nil : errand }
    /// Withdraws a waiting question about the chat's page: the person took it over.
    @ObservationIgnored public var withdrawQuestion: @MainActor (UUID?) -> Void = { _ in }
    /// Ends the chat's running answer. Stop, and closing the window, call it.
    @ObservationIgnored public var stopAnswer: @MainActor (UUID?) -> Void = { _ in }
    /// The answer the open errand was last used by.
    @ObservationIgnored private var answer: UUID?
    private(set) var errand: BrowserErrand?
    @ObservationIgnored nonisolated let rule: BrowserAddressRule
    private let store: @MainActor () -> WKWebsiteDataStore
    private let rules: URL
    /// The browser that is being made, one at a time, and whether anybody still wants it.
    @ObservationIgnored private var opening: (chat: UUID?, isWanted: Bool)?

    /// - Parameter folder: where WebKit keeps the compiled blocking rules.
    public convenience init(folder: URL) { self.init(rule: .shipped, rules: folder) }

    init(rule: BrowserAddressRule, rules: URL, store: @escaping @MainActor () -> WKWebsiteDataStore = { .nonPersistent() }) {
        (self.rule, self.rules, self.store) = (rule, rules, store)
    }

    // MARK: The app's side

    /// The chat was deleted, closed as a private chat, or made private.
    public func chatEnded(_ chat: UUID) {
        if opening?.chat == chat { opening?.isWanted = false }
        if errand?.chat == chat { end() }
    }

    /// The chat's answer is over, however it ended. The page stays open.
    public func answerEnded(_ chat: UUID?) {
        if opening?.chat == chat { opening?.isWanted = false }
        if errand?.chat == chat { errand?.finish() }
    }

    /// A question about a browser call is on screen, or was answered.
    public func isAsking(_ asks: Bool, in chat: UUID?) { if errand?.chat == chat { errand?.isAsking(asks) } }

    func point(at number: Int?, in chat: UUID?) { if errand?.chat == chat { errand?.point(at: number) } }

    func waitForTurn(in chat: UUID?) async { if errand?.chat == chat { await errand?.waitForTurn() } }

    /// Closes the page and forgets everything it saved.
    public func end() {
        opening?.isWanted = false
        guard let previous = errand else { return }
        previous.close()
        errand = nil
        withdrawQuestion(previous.chat)
        onWindowChange(nil, previous.chat)
    }

    // MARK: Calls

    func run(_ call: BrowserCall, scope: String?, chat: UUID?, answer: UUID, canAct: Bool = true,
             opened: @Sendable (URL) -> Void = { _ in }, progress: @Sendable (ToolProgress) -> Void) async -> ToolOutcome {
        guard allowsBrowsing(), !Task.isCancelled else { return BrowserErrand.failed("Browsing is unavailable.") }
        if case .open = call, errand?.chat != chat || errand == nil || (errand?.phase == .stopped && self.answer != answer) {
            if let errand, errand.chat != chat, errand.phase.isRunning { return BrowserErrand.failed("Another chat is using the browser. The person can stop it there.") }
            guard opening == nil else { return BrowserErrand.failed("The browser is still opening.") }
            opening = (chat, true)
            defer { opening = nil }
            do {
                try FileManager.default.createDirectory(at: rules, withIntermediateDirectories: true)
                guard let ruleStore = WKContentRuleListStore(url: rules) else { throw BrowserPageError.unreadable }
                let next = try await BrowserErrand(chat: chat, rule: rule, store: store(), rules: ruleStore, pages: pages)
                // The answer or its chat ended while the browser was opening.
                guard !Task.isCancelled, opening?.isWanted == true, allowsBrowsing() else { return BrowserErrand.failed("The browser was not opened.") }
                // Its chat went on with it meanwhile.
                if let errand, errand.chat != chat, errand.phase.isRunning { return BrowserErrand.failed("Another chat is using the browser. The person can stop it there.") }
                next.onStop = { [weak self] in self?.stopAnswer(chat) }
                next.onTakeOver = { [weak self] in self?.withdrawQuestion(chat) }
                // One for the other, so the window stays where it is.
                errand?.close()
                errand = next
                onWindowChange(next, chat)
            } catch {
                return BrowserErrand.failed("The browser could not start safely, so nothing was opened.")
            }
        }
        guard let errand, errand.chat == chat else { return BrowserErrand.failed(BrowserTools.nothingOpen) }
        if errand.phase == .finished, case .open = call { onWindowChange(errand, chat) }
        self.answer = answer
        return await errand.run(call, scope: scope, canAct: canAct, progress: progress, opened: opened)
    }
}
