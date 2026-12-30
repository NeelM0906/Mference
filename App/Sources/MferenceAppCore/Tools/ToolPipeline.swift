import Foundation
import Synchronization

/// Limits the caller sets per model (harness spec 3.1, 3.2).
public struct ToolPipelineLimits: Sendable, Hashable {
    /// Longest tool text the model reads; longer text keeps its head and
    /// tail with a marker between. The whole text goes back in the result.
    public var maxResultCharacters: Int
    /// Share of `maxResultCharacters` kept from the start (the rest from the end).
    public var headShare: Double
    /// A call still running after this is cancelled; nil means no limit.
    /// Per call, never a budget for the whole answer.
    public var callTimeout: Duration?
    /// After cancelling (timeout, Answer now, Stop), how long to wait for the
    /// tool to hand back what it has before giving up on it.
    public var cancelGrace: Duration

    public init(maxResultCharacters: Int = 16_000, headShare: Double = 0.7, callTimeout: Duration? = .seconds(120),
                cancelGrace: Duration = .seconds(3)) {
        self.maxResultCharacters = max(maxResultCharacters, 200)
        self.headShare = min(max(headShare, 0), 1)
        self.callTimeout = callTimeout
        self.cancelGrace = cancelGrace
    }

    public static let standard = ToolPipelineLimits()
}

/// How a call ended.
public enum ToolCallStatus: String, Sendable, Hashable, Codable {
    /// The tool ran (its outcome may still report a failure).
    case ran
    /// No tool has this name.
    case unknownTool
    /// The arguments did not fit the schema; the tool did not run.
    case badArguments
    /// A hook answered for the tool.
    case answeredByHook
    /// The mode or a setting refused it.
    case refused
    /// The person declined.
    case declined
    /// It ran past the call timeout and was cancelled.
    case timedOut
    /// Tool use is closed for this answer (`ToolAnswer.closeTools()`).
    case closed
    /// The tool was withdrawn earlier in this answer (it cannot help any more).
    case withdrawn
    /// The answer was stopped (Stop, Answer now) before the call finished,
    /// or while its question was waiting.
    case cancelled
    /// The answer was stopped while a change, send or delete was running.
    /// The call is never cut off: it goes on, and its true outcome comes
    /// later as `ToolPipelineEvent.finishedLater`.
    case stillRunning
}

/// One finished call: what the model reads, and the whole text for the
/// chat's record and the tool row.
public struct ToolCallResult: Sendable, Hashable {
    public var call: ToolCall
    /// The saved result's UUID. Model-generated call IDs can repeat.
    var writeReceiptID: UUID? = nil
    var requiredLocalCommit: ToolOutcome.LocalCommit?
    public var status: ToolCallStatus
    /// `content` is what the model reads (shortened when long).
    public var outcome: ToolOutcome
    /// The tool's whole text.
    public var fullContent: String
    /// Characters left out of `outcome.content`.
    public var charactersLeftOut: Int
    public var pluginID: String?
    public var effect: ToolEffect?
    public var presentation: ToolPresentation

    public init(call: ToolCall, status: ToolCallStatus, outcome: ToolOutcome, fullContent: String,
                charactersLeftOut: Int = 0, pluginID: String? = nil, effect: ToolEffect? = nil,
                presentation: ToolPresentation) {
        self.call = call
        self.status = status
        self.outcome = outcome
        self.fullContent = fullContent
        self.charactersLeftOut = charactersLeftOut
        self.pluginID = pluginID
        self.effect = effect
        self.presentation = presentation
    }
}

/// What the pipeline records, in order, for the chat's log.
public enum ToolPipelineEvent: Sendable, Hashable {
    case call(ToolCall)
    case permissionAsked(ToolApprovalRequest)
    case permissionAnswered(requestID: UUID, ToolApprovalAnswer)
    /// The answer was stopped while the question waited; the person did not answer.
    case permissionCancelled(requestID: UUID)
    case result(ToolCallResult)
    /// A call that was `.stillRunning` when the answer stopped has finished:
    /// its true outcome, status `.ran`, same call id. The chat shows it on
    /// the call's row and gives the model `ToolPipeline.lateNote(for:)`
    /// before its next request.
    case finishedLater(ToolCallResult)
}

/// An internal extension point around each call (the repeat guard, audit).
public protocol ToolCallHook: Sendable {
    /// Before the permission check. Return an outcome to answer the call
    /// without running it.
    func willRun(_ call: ToolCall, spec: ToolSpec, in answer: ToolAnswer) async -> ToolOutcome?
    /// After the result is final.
    func didRun(_ result: ToolCallResult, in answer: ToolAnswer) async
}

extension ToolCallHook {
    public func willRun(_ call: ToolCall, spec: ToolSpec, in answer: ToolAnswer) async -> ToolOutcome? { nil }
    public func didRun(_ result: ToolCallResult, in answer: ToolAnswer) async {}
}

/// The one path every tool call takes (harness spec 3.2): record the call →
/// check its arguments → check permission → ask if needed → run with a
/// timeout → shorten the result → record the result. Never throws: every
/// failure is a result the model can read.
public struct ToolPipeline: Sendable {
    static let exclusionConflict = "No change was made. The proposed content included something the person asked "
        + "to leave out. Explain this without repeating the excluded content."
    static let sourceChanged = "No change was made. A file source changed or is no longer available. Check the source again before retrying."
    static let noChangeRequested = "No change was made. Answer the person's request without changing anything."
    var writeReceiptID: UUID? = nil
    var unresolvedPriorWrite = false
    var repeatedWrite = false
    var writeIntent = ChatWriteIntent.ordinary
    var continuityReview = ChatContinuity.Review.clear
    var fileSources: [ChatCitation] = []
    public var limits: ToolPipelineLimits
    public var approvals: (any ToolApprovalAsking)?
    public var hooks: [any ToolCallHook]
    /// Looks at what each call that leaves the Mac would send.
    public var outbound: any OutboundChecking
    /// Asks before private text of the chat leaves in a call.
    public var asksBeforePrivateTextLeaves: Bool
    /// Receives each event as it happens.
    public var record: @Sendable (ToolPipelineEvent) -> Void

    public init(limits: ToolPipelineLimits = .standard, approvals: (any ToolApprovalAsking)? = nil,
                hooks: [any ToolCallHook] = [], outbound: any OutboundChecking = PrivacyCheck(),
                asksBeforePrivateTextLeaves: Bool = OpenAgentFeatures.asksBeforePrivateTextLeaves,
                record: @escaping @Sendable (ToolPipelineEvent) -> Void = { _ in }) {
        self.limits = limits
        self.approvals = approvals
        self.hooks = hooks
        self.outbound = outbound
        self.asksBeforePrivateTextLeaves = asksBeforePrivateTextLeaves
        self.record = record
    }

    public func run(_ call: ToolCall, in answer: ToolAnswer,
                    progress: @escaping @Sendable (ToolProgress) -> Void = { _ in }) async -> ToolCallResult {
        record(.call(call))
        if answer.toolsClosed {
            let spec = answer.known[call.name]
            return await finish(call, .closed, ToolOutcome(content: Self.closedMessage), plugin: spec?.plugin,
                                spec: spec?.spec, presentation: spec?.plugin.presentation(of: call)
                                    ?? ToolPresentation(title: call.name, summary: ""), in: answer)
        }
        guard let known = answer.known[call.name] else {
            let message = "There is no tool named \(call.name)."
            return await finish(call, .unknownTool, Self.failure(message), plugin: nil, spec: nil,
                                presentation: ToolPresentation(title: call.name, summary: ""), in: answer)
        }
        let spec = known.spec
        let presentation = known.plugin.presentation(of: call)
        func done(_ status: ToolCallStatus, _ outcome: ToolOutcome, late: Bool = false) async -> ToolCallResult {
            await finish(call, status, outcome, plugin: known.plugin, spec: spec, presentation: presentation,
                         in: answer, late: late)
        }
        func stopped() async -> ToolCallResult {
            await done(.cancelled, ToolOutcome(
                content: "Stopped before \(spec.title.lowercasedFirst) started, so it was not run."))
        }
        func refused(_ refusal: ToolRefusal) async -> ToolCallResult {
            let refusal = refusal == .webOff ? await answer.webRefusal(for: spec) ?? refusal : refusal
            return await done(.refused, Self.failure(refusal.message(tool: spec.title)))
        }
        if Task.isCancelled { return await stopped() }
        answer.noteUse(of: call.name)

        if answer.withdrawnTools.contains(call.name) {
            return await done(.withdrawn, ToolOutcome(
                content: "\(spec.title) cannot help any more in this answer, so it was not run. Answer from what "
                    + "you have."))
        }

        // Whoever registered it, and whatever the chat allows.
        if known.plugin.needsPrivateTextCheck, !asksBeforePrivateTextLeaves { return await refused(.unavailable) }

        // What cannot run at all is refused first: no question, and no
        // invitation to fix the arguments of a call that would be refused.
        let plugin = await answer.plugin(for: known)
        guard plugin.isThere else { return await refused(.unavailable) }
        if let refusal = answer.limitRefusal(of: call.name) { return await done(.refused, Self.failure(refusal)) }
        let revision = answer.permissionRevision(for: spec)
        let scope = known.plugin.grantScope(for: call)
        let grant = known.plugin.grant(for: call, spec: spec, scope: scope, live: plugin.live)
        var granted = false
        if let grant, let approvals {
            granted = await approvals.approvalGranted(grant, conversation: answer.request.conversation)
        }
        if Task.isCancelled { return await stopped() }
        let decision = answer.decision(for: spec, grantedForChat: granted)
        if case .refuse(let refusal) = decision { return await refused(refusal) }
        if let refusal = await answer.webRefusal(for: spec) { return await refused(refusal) }
        if spec.effect.isWrite, continuityReview == .conflict {
            return await done(.refused, Self.failure(Self.exclusionConflict,
                detail: "Stopped because the content included something you asked to leave out."))
        }
        if spec.effect.isWrite, writeIntent == .refuse {
            return await done(.refused, Self.failure(Self.noChangeRequested))
        }
        guard let session = known.session else { return await refused(.unavailable) }
        if let area = answer.waitingArea(of: call.name) {
            return await done(.refused, Self.failure(FindToolsPlugin.waitingNote(tool: call.name, area: area),
                                                     detail: "\(spec.title) was not ready to use yet."))
        }
        if let problem = ToolArguments.problem(with: call.arguments, schema: spec.definition.parameters)
            ?? known.plugin.argumentProblem(call) {
            let next = spec.effect.isWrite && problem.contains("unsupported")
                ? "Ask before dropping any details from the request." : "Fix the arguments and call it again."
            return await done(.badArguments, Self.failure(
                "\(call.name) was not run: \(problem) \(next)",
                detail: "\(spec.title): \(problem)"))
        }
        for hook in hooks {
            if let outcome = await hook.willRun(call, spec: spec, in: answer) {
                return await done(.answeredByHook, outcome)
            }
        }

        // Everything that leaves the Mac says first what it sends.
        var leaving: OutboundRequest?
        var marks: [OutboundMark] = []
        var mustReview = false
        // The record keeps nothing of a call with private text, whether or not
        // it asks: also when each part went there before, or came from there.
        var holdsPrivateText = false
        // One approval holds for the same part and receiver, but never for a
        // connection or a tool that sends or changes something.
        let mayRepeat = spec.effect == .leavesMac && known.live == nil
        if spec.leavesMac {
            guard let content = known.plugin.outbound(for: call) else {
                return await done(.refused, Self.failure(
                    "\(spec.title) was not run because it cannot show what it would send. Answer without it."))
            }
            let request = OutboundRequest(tool: spec.title, content: content,
                                          conversation: answer.request.conversation)
            switch await outbound.check(request, personWrote: answer.personWrote) {
            case .clear: break
            case .review(let found): (marks, mustReview) = (found, found.isEmpty)
            case .refuse(let reason): return await done(.refused, Self.failure(reason))
            }
            if asksBeforePrivateTextLeaves {
                // What was read at the receiver may go back there.
                let receiver = ToolPlace(plugin: known.plugin.id, name: content.destination)
                marks += Self.unmarked(answer.copiedPrivateText(in: content, besides: receiver), besides: marks, in: content)
                holdsPrivateText = answer.isPrivate(content, plugin: known.plugin.id)
            }
            holdsPrivateText = holdsPrivateText || mustReview || !marks.isEmpty
            let allowed = marks.filter { mayRepeat && answer.mayLeave($0, to: content.destination) }
            // The card names what is new first.
            marks = marks.filter { !allowed.contains($0) } + allowed
            mustReview = mustReview || marks.count > allowed.count
            leaving = request
        }

        // Hooks and approval previews can suspend. Never start a call on an
        // obsolete automatic permission or an obsolete chat grant.
        let changed = Self.failure("\(spec.title) was not run because permissions changed.")
        guard revision == answer.permissionRevision(for: spec) else { return await done(.refused, changed) }
        let requireReview = unresolvedPriorWrite || repeatedWrite || writeIntent == .confirm || continuityReview == .check
            || !fileSources.isEmpty || mustReview
        var reviewedDraft = false
        var reviewedItemTitle: String?
        var chosen: Set<String>?
        let review: ToolDecision = requireReview ? .ask(mayAllowForChat: false) : decision
        if case .ask(let mayAllowForChat) = review {
            guard let approvals else {
                return await done(.refused, Self.failure(
                    "\(spec.title) needs the person's approval, which cannot be asked here. Answer without it."))
            }
            let proposed = await known.plugin.approvalPresentation(of: call)
            if Task.isCancelled { return await stopped() }
            var preview = proposed
            if let leaving, !marks.isEmpty {
                preview.marks = marks
                let parts = marks.map { "“\($0.text)”, \($0.reason)" }
                if preview.choices?.isEmpty != false {
                    preview.preview = leaving.content.fields.map { "\($0.label): \($0.text)" }.joined(separator: "\n")
                    let receiver = leaving.content.destination
                    preview.summary = "This would send " + parts[0] + (parts.count > 1 ? ", and \(parts.count - 1) more," : ",")
                        + (receiver == OutboundContent.webSearch ? " in a web search." : " to \(receiver).")
                        // "Allow once" is the only yes on this card (`letLeave`).
                        + (mayRepeat ? " A yes counts for the same details there until this answer is done." : "")
                } else {
                    // Boxes show each receiver, in the plugin's own words, but
                    // not the whole text: name every private part.
                    let own = preview.summary
                    preview.summary = [own.isEmpty || ".?!".contains(own.last!) ? own : own + ".", "This includes " + parts.joined(separator: "; ") + "."]
                        .filter { !$0.isEmpty }.joined(separator: " ")
                }
            }
            if !fileSources.isEmpty {
                let valid = await sourcesAreCurrent(in: answer)
                if Task.isCancelled { return await stopped() }
                guard valid else { return await done(.refused, Self.failure(Self.sourceChanged)) }
                let names = fileSources.prefix(3).map {
                    String($0.url.lastPathComponent.split(whereSeparator: \.isNewline).joined(separator: " ").prefix(80))
                }.joined(separator: ", ")
                preview.summary += " · \(names)"
                if fileSources.allSatisfy({ $0.fileNeedsVerification != false }) {
                    preview.summary = "Check who these files concern. " + preview.summary
                }
            }
            if unresolvedPriorWrite {
                preview.summary = "A previous change is unconfirmed. Check before repeating. " + preview.summary
            } else if repeatedWrite {
                preview.summary = "This change already succeeded. Repeat it? " + preview.summary
            } else if continuityReview == .check {
                preview.summary = "Check that the details match your corrections and exclusions. " + preview.summary
            } else if writeIntent == .confirm {
                preview.summary = "Check that you want this change. " + preview.summary
            }
            let request = ToolApprovalRequest(conversation: answer.request.conversation, toolName: call.name,
                                              pluginID: known.plugin.id, effect: spec.effect,
                                              presentation: preview,
                                              mayAllowForChat: mayAllowForChat && grant != nil, grant: grant)
            guard revision == answer.permissionRevision(for: spec) else { return await done(.refused, changed) }
            record(.permissionAsked(request))
            let answered = await approvals.requestReply(request)
            let reply = answered.answer
            chosen = answered.chosen
            // Nobody answered (Stop, the chat closed): not the person's no.
            // A real answer is logged even when Stop follows it; the stop
            // check below then keeps the call from starting.
            if reply == .cancelled {
                record(.permissionCancelled(requestID: request.id))
                return await done(.cancelled, ToolOutcome(
                    content: "Stopped before \(spec.title.lowercasedFirst) was answered, so it was not run."))
            }
            record(.permissionAnswered(requestID: request.id, reply))
            guard reply.approves else {
                if let leaving { answer.takeBack(from: leaving.content.destination) }
                return await done(.declined, ToolOutcome(
                    content: marks.isEmpty || spec.effect.isWrite
                        ? "The person declined, so \(spec.title.lowercasedFirst) was not run. Do not try it "
                            + "again unless they ask; answer without it."
                        : "The person did not want these private details sent: "
                            + marks.map { "“\($0.text)”" }.joined(separator: ", ")
                            + ". You may try once more without them, or answer without it.",
                    steps: [ChatStep(kind: .failed, detail: "Declined: \(spec.title)")]))
            }
            if known.plugin is MailDraftPlugin, call.name == MailDraftPlugin.draftMail.name,
               fileSources.isEmpty, preview.kind == .mailDraft, let shown = preview.preview,
               let body = AppleChangeTools.body(call, "body") {
                reviewedDraft = shown.utf8.elementsEqual(body.utf8)
            }
            if fileSources.isEmpty,
               (known.plugin is NoteChangePlugin && call.name == NoteChangePlugin.createNote.name
                || known.plugin is CalendarChangePlugin && call.name == CalendarChangePlugin.addReminder.name),
               let title = AppleChangeTools.string(call, "title"),
               proposed.summary.utf8.elementsEqual(title.utf8),
               preview.summary.utf8.suffix(title.utf8.count).elementsEqual(title.utf8) {
                reviewedItemTitle = title
            }
            // Things may have changed while the question waited.
            if Task.isCancelled { return await stopped() }
            if answer.toolsClosed {
                return await done(.closed, ToolOutcome(content: Self.closedMessage))
            }
            if answer.withdrawnTools.contains(call.name) {
                return await done(.withdrawn, ToolOutcome(
                    content: "\(spec.title) cannot help any more in this answer, so it was not run. Answer from "
                        + "what you have."))
            }
            if case .refuse(let refusal) = answer.decision(for: spec, grantedForChat: true) {
                return await refused(refusal)
            }
            // Calendar items may have moved or changed while their card was open.
            if spec.effect.isWrite, await known.plugin.approvalPresentation(of: call) != proposed {
                return await done(.refused, Self.failure(
                    "\(spec.title) was not run because the details changed during review. Check the latest details and ask again."))
            }
            if !fileSources.isEmpty {
                let valid = await sourcesAreCurrent(in: answer)
                if Task.isCancelled { return await stopped() }
                guard valid else { return await done(.refused, Self.failure(Self.sourceChanged)) }
            }
        }

        /// What may have changed since the call was allowed: Web and Offline
        /// mode, whatever the tool does, whether its plugin is still there,
        /// permissions, where the call goes and what it sends, and Stop. Nil
        /// when the call may still start.
        func overtaken() async -> ToolCallResult? {
            if let refusal = await answer.webRefusal(for: spec) { return await refused(refusal) }
            let latest = await answer.plugin(for: known)
            guard latest.isThere else { return await refused(.unavailable) }
            if let refusal = answer.limitRefusal(of: call.name) { return await done(.refused, Self.failure(refusal)) }
            // A scope the call relies on ended if its plugin changed meanwhile.
            if case .scope? = grant, review == .run, latest.live != plugin.live,
               answer.decision(for: spec, grantedForChat: false) != .run {
                return await done(.refused, changed)
            }
            guard revision == answer.permissionRevision(for: spec) else { return await done(.refused, changed) }
            if answer.toolsClosed { return await done(.closed, ToolOutcome(content: Self.closedMessage)) }
            // A stopped answer starts nothing new.
            if Task.isCancelled { return await stopped() }
            // A page may have moved to another site since the call was allowed.
            guard known.plugin.grantScope(for: call) == scope,
                  leaving == nil || known.plugin.outbound(for: call) == leaving?.content else {
                return await done(.refused, Self.failure(
                    "\(spec.title) was not run because where it goes, or what it would send, has changed since. "
                        + "Look again before you repeat it."))
            }
            return nil
        }
        if let result = await overtaken() { return result }

        var asked = false
        if case .ask = review { asked = true }
        if let leaving {
            var sent = leaving
            if let chosen, let content = known.plugin.outbound(for: call, chosen: chosen) { sent.content = content }
            if asked, chosen == nil, mayRepeat { answer.letLeave(marks, to: leaving.content.destination) }
            if asked || !marks.isEmpty || known.plugin.isRecorded(call) {
                await outbound.record(OutboundRow(sent, hadPrivateText: holdsPrivateText, isPrivateChat: answer.isPrivateChat,
                                                  answer: asked ? .approved : .notAsked, date: .now))
                // Saving the row took time.
                if let result = await overtaken() { return result }
            }
        }

        // Progress stops with the call: a tool given up on cannot post into
        // later steps.
        let open = Mutex(true)
        let pages = Mutex<[URL]>([])
        var running = ToolRunContext(conversation: answer.request.conversation) { event in
            // A search reads its best results by itself.
            if call.name == "web_search", case .started(.reading(let urls)) = event { pages.withLock { $0 += urls } }
            open.withLock { isOpen in if isOpen { progress(event) } }
        }
        running.scope = scope
        running.mayStillStart = {
            guard await answer.hasPlugin(for: known), await answer.webRefusal(for: spec) == nil,
                  answer.limitRefusal(of: spec.name) == nil else { return false }
            return open.withLock { $0 } && !answer.toolsClosed && revision == answer.permissionRevision(for: spec)
        }
        running.chosen = chosen
        running.opened = { url in pages.withLock { $0.append(url) } }
        /// The pages since the last look.
        @Sendable func opened() -> [URL] { pages.withLock { let new = $0; $0 = []; return new } }
        if known.plugin is FindToolsPlugin {
            running.bringIn = { FindToolsPlugin.outcome(await answer.bringIn($0), area: $0) }
        }
        let context = running
        // A change, send or delete is never cut off: it gets no timeout and
        // is not cancelled. A stop returns at once and the write goes on.
        let abandons = spec.effect == .reads || spec.effect == .leavesMac
        let (raw, ending, work) = await Self.runCancellable(limits: limits, abandons: abandons) {
            guard revision == answer.permissionRevision(for: spec) else { return changed }
            return await session.run(call, context: context)
        }
        open.withLock { $0 = false }
        // However it ended, the model reads what it returned. Held first: a
        // page's address can repeat what the page says.
        if let raw, known.plugin.returnsPrivateText {
            answer.hold(raw.content, from: ToolPlace(plugin: known.plugin.id, name: raw.readAt))
        }
        let approval: OutboundRow.Answer = asked ? .approved : .notAsked, callIsPrivate = holdsPrivateText
        // Without a result there is nothing to compare the pages with yet: they
        // wait for it below.
        if raw != nil || !known.plugin.returnsPrivateText {
            await recordPages(opened(), plugin: known.plugin.id, callIsPrivate: callIsPrivate, approval: approval, in: answer)
        }
        // A tool that is stopped can still open a page before it notices.
        if ending != .finished {
            Task {
                let outcome = await work.value
                if known.plugin.returnsPrivateText {
                    answer.hold(outcome.content, from: ToolPlace(plugin: known.plugin.id, name: outcome.readAt))
                }
                await recordPages(opened(), plugin: known.plugin.id, callIsPrivate: callIsPrivate, approval: approval, in: answer)
            }
        }
        if !abandons {
            // It finished first: what it returned is what happened.
            if var raw {
                raw.reviewedDraft = reviewedDraft && raw.localCommit == .draftPlaced
                if let title = raw.savedItemTitle, reviewedItemTitle?.utf8.elementsEqual(title.utf8) != true {
                    raw.savedItemTitle = nil
                }
                return await done(.ran, answer.numbered(raw))
            }
            // Stopped while it runs: say the outcome is not known yet, and
            // report the true one when it comes.
            let pending = await done(.stillRunning, ToolOutcome(content: Self.stillRunningMessage(spec.title)))
            Task {
                let outcome = await work.value
                _ = await done(.ran, answer.numbered(outcome), late: true)
            }
            return pending
        }
        switch ending {
        case .finished:
            return await done(.ran, answer.numbered(raw ?? Self.failure("\(spec.title) returned nothing.")))
        case .timedOut:
            let seconds = max(1, Int(((limits.callTimeout ?? .zero) / .seconds(1)).rounded(.up)))
            let outcome = raw.map { answer.numbered($0) }
                ?? Self.failure("\(spec.title) took longer than \(seconds) \(seconds == 1 ? "second" : "seconds") "
                    + "and was stopped. Answer without it, or try something simpler.")
            return await done(.timedOut, outcome)
        case .cancelled:
            return await done(.cancelled, raw.map { answer.numbered($0) }
                              ?? ToolOutcome(content: "Stopped before \(spec.title.lowercasedFirst) finished."))
        }
    }

    /// The copied parts the check did not mark itself. A name inside a marked
    /// address still counts where it stands alone.
    static func unmarked(_ copied: [OutboundMark], besides marks: [OutboundMark],
                         in content: OutboundContent) -> [OutboundMark] {
        guard !marks.isEmpty else { return copied }
        let found = marks.map(\.text).sorted { $0.count > $1.count }
        let rest = content.fields.map { field in found.reduce(field.text) { $0.replacing($1, with: "\n") } }
        return copied.filter { part in
            !found.contains { $0.contains(part.text) } || rest.contains { $0.contains(part.text) }
        }
    }

    /// Each page a call opened by itself gets one row, as a page the model
    /// opens does. It keeps nothing when the call held private text, as the
    /// address may tell, or when the address holds some of another place.
    private func recordPages(_ pages: [URL], plugin: String, callIsPrivate: Bool, approval: OutboundRow.Answer,
                             in answer: ToolAnswer) async {
        var seen: Set<URL> = []
        for page in pages {
            guard let host = page.host(percentEncoded: false), seen.insert(page).inserted else { continue }
            var content = OutboundContent(destination: host, fields: [.page(page.absoluteString)]), isPrivate = callIsPrivate
            if asksBeforePrivateTextLeaves, !isPrivate {
                isPrivate = answer.isPrivate(content, plugin: plugin, countsOwn: false)
                // The page's own text is in its address, such as a booking's
                // number: the site is enough.
                if !isPrivate, answer.isPrivate(content, plugin: plugin) { content.fields = [OutboundField("Page", host)] }
            }
            let request = OutboundRequest(tool: "Open a page", content: content, conversation: answer.request.conversation)
            await outbound.record(OutboundRow(request, hadPrivateText: isPrivate, isPrivateChat: answer.isPrivateChat,
                                              answer: approval, date: .now))
        }
    }

    private func finish(_ call: ToolCall, _ status: ToolCallStatus, _ outcome: ToolOutcome,
                        plugin: (any ToolPlugin)?, spec: ToolSpec?, presentation: ToolPresentation,
                        in answer: ToolAnswer, late: Bool = false) async -> ToolCallResult {
        answer.withdraw(outcome.withdrawnTools)
        var full = outcome.content
        if status == .ran, let plugin, plugin.returnsPrivateText {
            answer.hold(full, from: ToolPlace(plugin: plugin.id, name: outcome.readAt))
        }
        var (short, leftOut) = plugin?.mayShortenResults == false ? (full, 0) : Self.shorten(full, limits: limits)
        var shortened = outcome
        if late { shortened.savedItemTitle = nil }
        if status == .ran, !late, !outcome.steps.contains(where: { $0.kind == .failed }) {
            let opened = await answer.opened(with: call.name)
            if opened.added { shortened.madeProgress = true }
            if let note = opened.note {
                full += "\n\n" + note
                short += "\n\n" + note
            }
        }
        shortened.content = short
        var result = ToolCallResult(call: call, status: status, outcome: shortened, fullContent: full,
                                    charactersLeftOut: leftOut, pluginID: plugin?.id, effect: spec?.effect,
                                    presentation: presentation)
        result.writeReceiptID = writeReceiptID
        if plugin is MailDraftPlugin, call.name == MailDraftPlugin.draftMail.name {
            result.requiredLocalCommit = .draftPlaced
        } else if plugin is CalendarChangePlugin, call.name == CalendarChangePlugin.addReminder.name {
            result.requiredLocalCommit = .reminderStored
        }
        for hook in hooks { await hook.didRun(result, in: answer) }
        record(late ? .finishedLater(result) : .result(result))
        return result
    }

    /// What the model reads when the answer stopped during a change, send
    /// or delete that goes on.
    static func stillRunningMessage(_ title: String) -> String {
        "\(title) was still running when the answer stopped, so its outcome is not known yet. It was not "
            + "cancelled and may still finish. Do not say it was done or that it failed, and do not run it again; "
            + "its result will be added to this chat when it finishes."
    }

    /// The note the chat gives the model before its next request, once a
    /// `.stillRunning` call has finished (`ToolPipelineEvent.finishedLater`).
    public static func lateNote(for result: ToolCallResult) -> String {
        "\(result.presentation.title) was still running when an earlier answer stopped. It has finished now "
            + "(call \(result.call.id)). What it returned:\n\(ToolEvidenceText.escapingControls(result.outcome.content))"
    }

    /// What a call gets once tools are closed for the answer.
    public static let closedMessage = "Tools are closed for this answer, so the call was not run. Write your "
        + "answer now from what you already have."

    private func sourcesAreCurrent(in answer: ToolAnswer) async -> Bool {
        guard !Task.isCancelled, !answer.toolsClosed, !answer.withdrawnTools.contains("search_files"),
              let files = answer.known["search_files"],
              let session = files.session as? ToolboxSession, let toolbox = session.toolbox as? FilesToolbox
        else { return false }
        if case .refuse = answer.decision(for: files.spec, grantedForChat: false) { return false }
        return await toolbox.sourcesAreCurrent(fileSources)
    }

    static func failure(_ message: String, detail: String? = nil) -> ToolOutcome {
        ToolOutcome(content: message, steps: [ChatStep(kind: .failed, detail: detail ?? message)])
    }

    // MARK: Shortening

    /// Head and tail of `text` with "… N characters left out …" between
    /// (harness spec 3.1). Cuts at line ends when one is near, so a line is
    /// not split. Deterministic, so the same result always reads the same.
    public static func shorten(_ text: String, limits: ToolPipelineLimits) -> (text: String, leftOut: Int) {
        let total = text.count
        let budget = min(max(limits.maxResultCharacters, 200), Int.max / 2)
        // Cutting less than the marker's own length would only add text.
        guard total > budget + 64 else { return (text, 0) }
        let share = limits.headShare.isFinite ? min(max(limits.headShare, 0), 1) : 0.7
        var headCount = min(Int((Double(budget) * share).rounded(.down)), budget)
        var tailCount = budget - headCount
        let slack = budget / 10
        // Prefer ending the head, and starting the tail, at a line break.
        let headEnd = text.index(text.startIndex, offsetBy: headCount)
        if let newline = text[..<headEnd].lastIndex(of: "\n"),
           text.distance(from: newline, to: headEnd) <= slack {
            headCount = text.distance(from: text.startIndex, to: newline)
        }
        let tailStart = text.index(text.endIndex, offsetBy: -tailCount)
        if let newline = text[tailStart...].firstIndex(of: "\n"),
           text.distance(from: tailStart, to: newline) <= slack {
            tailCount = text.distance(from: text.index(after: newline), to: text.endIndex)
        }
        let leftOut = total - headCount - tailCount
        let number = leftOut.formatted(.number.locale(Locale(identifier: "en_US")))
        let noun = leftOut == 1 ? "character" : "characters"
        return ("\(text.prefix(headCount))\n… \(number) \(noun) left out …\n\(text.suffix(tailCount))", leftOut)
    }

    // MARK: Running

    enum Ending: Sendable, Hashable {
        case finished
        case timedOut
        /// The caller's task was cancelled (Stop, Answer now).
        case cancelled
    }

    /// Runs `work` in its own task, returned so the caller can follow it. On
    /// timeout or cancellation it cancels the work and waits `cancelGrace`
    /// for what the tool has so far; a tool that ignores cancellation is left
    /// behind (nil outcome), not waited on. With `abandons` false there is no
    /// timeout, and a stop returns at once (nil outcome) without cancelling
    /// the work, which goes on.
    static func runCancellable(limits: ToolPipelineLimits, abandons: Bool = true,
                               _ work: @escaping @Sendable () async -> ToolOutcome)
        async -> (ToolOutcome?, Ending, Task<ToolOutcome, Never>) {
        let race = Race(task: Task { await work() }, grace: abandons ? limits.cancelGrace : nil)
        let (outcome, ending) = await withTaskCancellationHandler {
            await withCheckedContinuation { (continuation: CheckedContinuation<(ToolOutcome?, Ending), Never>) in
                race.start(continuation)
                race.addTimer(Task { race.resolve(await race.task.value) })
                if abandons, let timeout = limits.callTimeout {
                    race.addTimer(Task {
                        try? await Task.sleep(for: timeout)
                        guard !Task.isCancelled else { return }
                        race.stop(.timedOut)
                    })
                }
            }
        } onCancel: {
            race.stop(.cancelled)
        }
        return (outcome, ending, race.task)
    }

    /// The first of: the work's outcome, or the end of the grace period after
    /// a stop. Resumes its continuation exactly once.
    private final class Race: Sendable {
        private struct State {
            var continuation: CheckedContinuation<(ToolOutcome?, Ending), Never>?
            var ending: Ending = .finished
            var done = false
            /// A stop that came before `start` (the caller was already cancelled).
            var earlyStop: Ending?
            var timers: [Task<Void, Never>] = []
        }

        let task: Task<ToolOutcome, Never>
        /// Nil: never cancel the work; a stop returns at once and it goes on.
        private let grace: Duration?
        private let state = Mutex(State())

        init(task: Task<ToolOutcome, Never>, grace: Duration?) {
            self.task = task
            self.grace = grace
        }

        func start(_ continuation: CheckedContinuation<(ToolOutcome?, Ending), Never>) {
            let early = state.withLock { state -> Ending? in
                state.continuation = continuation
                defer { state.earlyStop = nil }
                return state.earlyStop
            }
            if let early { stop(early) }
        }

        func addTimer(_ timer: Task<Void, Never>) {
            let cancelNow = state.withLock { state -> Bool in
                if state.done { return true }
                state.timers.append(timer)
                return false
            }
            if cancelNow { timer.cancel() }
        }

        func resolve(_ outcome: ToolOutcome?) {
            let resumed = state.withLock { state
                -> (CheckedContinuation<(ToolOutcome?, Ending), Never>, Ending, [Task<Void, Never>])? in
                guard !state.done, let continuation = state.continuation else { return nil }
                state.done = true
                state.continuation = nil
                defer { state.timers = [] }
                return (continuation, state.ending, state.timers)
            }
            guard let (continuation, ending, timers) = resumed else { return }
            timers.forEach { $0.cancel() }
            continuation.resume(returning: (outcome, ending))
        }

        /// Cancels the work; after the grace period gives up waiting for it.
        func stop(_ ending: Ending) {
            let proceed = state.withLock { state -> Bool in
                guard !state.done else { return false }
                guard state.continuation != nil else {
                    state.earlyStop = state.earlyStop ?? ending
                    return false
                }
                if state.ending == .finished { state.ending = ending }
                return true
            }
            guard proceed else { return }
            // Work that is never cut off is not cancelled: a change half made
            // is worse than one finished. The caller hears now that it goes on.
            guard let grace else {
                resolve(nil)
                return
            }
            task.cancel()
            addTimer(Task {
                try? await Task.sleep(for: grace)
                guard !Task.isCancelled else { return }
                self.resolve(nil)
            })
        }
    }
}

extension String {
    /// "Search the web" → "search the web", for use mid-sentence.
    var lowercasedFirst: String {
        guard let first else { return self }
        return first.lowercased() + dropFirst()
    }
}
