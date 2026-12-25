import Foundation
@testable import MferenceAppCore
@testable import MferenceAppUI
import Testing

/// Composer v2 over the live chat model (harness adoption, team U wiring),
/// model-free.
@Suite struct LiveChatHarnessTests {
    private static func answer(requests: Int, prompt: Int, cached: Int?, written: Int, decode: Double?,
                               prefill: Double? = nil, firstToken: Duration? = nil) -> AnswerStats {
        var stats = AnswerStats()
        stats.requests = requests
        stats.promptTokens = prompt
        stats.cachedPromptTokens = cached
        stats.completionTokens = written
        stats.decodeSeconds = decode
        stats.prefillSeconds = prefill
        stats.timeToFirstToken = firstToken
        stats.modelTime = .seconds(3)
        stats.toolTime = .seconds(2)
        return stats
    }

    @Test func metricsShowTheLatestAnswerAndTheChatTotals() throws {
        var stats = ChatStats()
        stats.update(current: Self.answer(requests: 1, prompt: 1_000, cached: 0, written: 100, decode: 4,
                                          firstToken: .seconds(2)))
        stats.finishCurrent()
        var current = Self.answer(requests: 3, prompt: 3_000, cached: 2_400, written: 200, decode: 5, prefill: 2,
                                  firstToken: .seconds(1))
        current.draftTokensProposed = 100
        current.draftTokensAccepted = 60
        stats.update(current: current)
        let context = ContextUsage(window: 32_768, trigger: 26_214, instructions: 1_200, tools: 800, summary: 0,
                                   conversation: 5_000)
        let metrics = LiveChatMapping.metrics(stats: stats, context: context)

        let speed = try #require(metrics.speed)
        #expect(speed.turns == 2 && speed.steps == 3)
        #expect(speed.writingTokensPerSecond == 40)
        #expect(speed.readingTokensPerSecond == 300)
        #expect(speed.firstTokenLast == 1 && speed.firstTokenAverage == 1.5)
        #expect(speed.modelTime == 3 && speed.toolTime == 2)
        #expect(speed.draftAcceptance == 0.6)
        let cache = try #require(metrics.cache)
        #expect(cache.lastPrompt == 3_000 && cache.lastReused == 2_400 && cache.lastWritten == 200)
        #expect(cache.chatRead == 4_000 && cache.chatReused == 2_400)
        let shown = try #require(metrics.context)
        #expect(shown.used == 7_000 && shown.window == 32_768 && shown.isEstimate)
        #expect(abs(shown.summarizeAt - 0.8) < 0.001)
    }

    @MainActor @Test func cachePillUsesTheLatestAnswerAndLabelsDrafting() throws {
        var stats = ChatStats()
        stats.update(current: Self.answer(requests: 1, prompt: 8_000, cached: 0, written: 100, decode: 1))
        stats.finishCurrent()
        stats.update(current: Self.answer(requests: 1, prompt: 8_200, cached: 8_000, written: 100, decode: 1))
        let usage = ContextUsage(window: 32_768, trigger: 26_214, instructions: 50, tools: 0, summary: 0,
                                 conversation: 400, measuredPrompt: 8_200)
        let metrics = LiveChatMapping.metrics(stats: stats, context: usage)
        let cache = try #require(metrics.cache)
        #expect(cache.reusedFraction == 8_000.0 / 8_200.0)
        #expect(cache.chatRead == 16_200)
        #expect(metrics.context?.used == 8_200)
        #expect(metrics.context?.isEstimate == false)
        var drafted = Self.answer(requests: 1, prompt: 8_200, cached: 0, written: 100, decode: 1)
        drafted.draftTokensProposed = 100
        stats.update(current: drafted)
        let draft = try #require(LiveChatMapping.metrics(stats: stats, context: nil).cache)
        #expect(MetricsFormat.cachePill(draft, style: .compact) == "Draft decoding")
        drafted.draftDisablesReuse = false
        stats.update(current: drafted)
        let fresh = try #require(LiveChatMapping.metrics(stats: stats, context: nil).cache)
        #expect(MetricsFormat.cachePill(fresh, style: .compact) == "0% reused")
        drafted.draftTokensProposed = nil
        drafted.draftDisablesReuse = true
        stats.update(current: drafted)
        #expect(LiveChatMapping.metrics(stats: stats, context: nil).cache?.draftDecoding == true)
        let measured = try #require(metrics.context)
        let width = ContextPanel.barWidths(measured, width: 100).reduce(0, +)
        #expect(abs(width - 100 * 8_200.0 / 32_768) < 0.001)
    }

    @Test func metricsLeaveOutWhatTheEngineDidNotReport() {
        var stats = ChatStats()
        // Apple's model: no decode timing, no cache reuse.
        stats.update(current: Self.answer(requests: 1, prompt: 500, cached: nil, written: 50, decode: nil))
        let metrics = LiveChatMapping.metrics(stats: stats, context: ContextUsage(
            window: 0, trigger: 0, instructions: 10, tools: 0, summary: 0, conversation: 10))
        #expect(metrics.speed == nil && metrics.cache == nil && metrics.context == nil)
        #expect(LiveChatMapping.metrics(stats: nil, context: nil) == ChatMetricsSnapshot())
    }

    @Test func busyOnlyInTheChatWhoseAnswerRuns() {
        let a = UUID(), b = UUID()
        #expect(LiveChatMapping.isAnswering(isGenerating: true, selected: a, generating: a))
        #expect(!LiveChatMapping.isAnswering(isGenerating: true, selected: b, generating: a))
        #expect(!LiveChatMapping.isAnswering(isGenerating: false, selected: a, generating: a))
        #expect(!LiveChatMapping.isAnswering(isGenerating: true, selected: nil, generating: nil))
    }

    @Test func theQueueStaysWithItsChatAndKeepsItsFiles() {
        let a = UUID(), b = UUID()
        let file = ChatAttachment(filename: "notes.pdf", kind: .document, byteCount: 1, text: "x")
        let messages = [QueuedMessage(text: "First"), QueuedMessage(text: "With a file", attachments: [file])]
        #expect(LiveChatMapping.queued(messages, owner: a, selected: b).isEmpty)
        let shown = LiveChatMapping.queued(messages, owner: a, selected: a)
        #expect(shown.map(\.text) == ["First", "With a file"])
        #expect(shown.map(\.isEditable) == [true, false])
        #expect(shown[1].displayText == "With a file · 1 file")
        #expect(!LiveChatMapping.isEditable(messages[1]))
    }

    @Test func queueingWhileIdleLeavesTheDraftAlone() throws {
        let container = try AppModelContainer.inMemory()
        let chat = ChatViewModel(service: ScriptedEngineService(), store: ConversationStore(container: container))
        let harness = LiveChatHarness(chat: chat)
        chat.draft = "Keep me"
        #expect(!harness.enqueue(chat.draft))
        #expect(!harness.steer(chat.draft))
        #expect(chat.draft == "Keep me" && chat.queuedMessages.isEmpty)
        #expect(!harness.isAnswering && !harness.canAnswerNow)
        #expect(harness.canSendQueuedNow)
    }

    @Test func toolStepsGroupUnderTheirAnswerWithTheirOutput() throws {
        let question = UUID(), callTurn = UUID(), result = UUID(), page = UUID(), answer = UUID()
        let search = ToolCall(id: "c1", name: "web_search", arguments: .object(["query": .string("tides")]),
                              argumentsJSON: "{}")
        let open = ToolCall(id: "c2", name: "open_page",
                            arguments: .object(["url": .string("https://example.com/tides")]), argumentsJSON: "{}")
        let output = (1...40).map { "line \($0)" }.joined(separator: "\n")
        let layout = LongChatLayout([
            .init(id: question, index: 0, role: .user, content: "When is high tide?"),
            .init(id: callTurn, index: 1, role: .assistant, content: "", toolCalls: [search, open]),
            .init(id: result, index: 2, role: .tool, content: output, toolCallID: "c1", toolName: "web_search"),
            .init(id: page, index: 3, role: .tool, content: "Page", toolCallID: "c2", toolName: "open_page"),
            .init(id: answer, index: 4, role: .assistant, content: "At 6.",
                  steps: [.search("tides", results: 8), .elapsed(seconds: 12)]),
        ], summary: nil, reminders: [3: 3], shortened: [2])

        let group = try #require(layout.groups[answer])
        #expect(layout.groups.count == 1 && layout.divider == nil)
        #expect(group.rows.map(\.kind) == [.webSearch, .readPage])
        #expect(group.rows.map(\.subject) == ["tides", "https://example.com/tides"])
        #expect(group.rows[0].outcome == .shortened)
        #expect(group.rows[1].outcome == .reminded(repeatCount: 3))
        #expect(group.duration == 12)
        // The full output is kept; the row folds it to head and tail.
        #expect(group.rows[0].output == output)
        #expect(OutputFold(try #require(group.rows[0].output)).isFolded)
    }

    /// A mail step that lacked Full Disk Access offers to reopen Mference once
    /// the person went to its pane. Only the last one does, and it stays in
    /// view when the steps are folded.
    @Test(arguments: [true, false]) func theLastMailStepWithoutAccessOffersToReopen(offers: Bool) throws {
        let refusal = "Mail was not read: Mference does not have Full Disk Access. The person can turn it on."
        let answers = [UUID(), UUID(), UUID()], texts = [refusal, refusal, "Mail could not be read just now."]
        var messages: [LongChatLayout.Stored] = [], results: [Int: ToolResultMark] = [:]
        for (turn, answer) in answers.enumerated() {
            let call = ToolCall(id: "c\(turn)", name: "find_mail", arguments: .object([:]), argumentsJSON: "{}")
            let first = messages.count
            messages += [.init(id: UUID(), index: first, role: .user, content: "Q"),
                         .init(id: UUID(), index: first + 1, role: .assistant, content: "", toolCalls: [call]),
                         .init(id: UUID(), index: first + 2, role: .tool, content: texts[turn], toolCallID: call.id,
                               toolName: "find_mail"),
                         .init(id: answer, index: first + 3, role: .assistant, content: "A")]
            results[first + 2] = .failed
        }
        let layout = LongChatLayout(messages, summary: nil, results: results, offersReopen: offers)
        let offered = try answers.map { try #require(layout.groups[$0]).rowsShownFolded.compactMap(\.open) }
        #expect(offered == [[], offers ? [.reopenMference] : [], []])
        #expect(ToolOpenTarget.reopenMference.buttonTitle == "Reopen Mference")
    }

    @Test func searchesShowTheirResultCount() throws {
        let answer = UUID()
        let search = ToolCall(id: "c1", name: "web_search", arguments: .object(["query": .string("tides")]),
                              argumentsJSON: "{}")
        let layout = LongChatLayout([
            .init(id: UUID(), index: 0, role: .user, content: "Q"),
            .init(id: UUID(), index: 1, role: .assistant, content: "", toolCalls: [search]),
            .init(id: UUID(), index: 2, role: .tool, content: "r", toolCallID: "c1", toolName: "web_search"),
            .init(id: answer, index: 3, role: .assistant, content: "A", steps: [.search("tides", results: 8)]),
        ], summary: nil)
        #expect(try #require(layout.groups[answer]).rows.first?.outcome == .done("8 results"))
    }

    @Test func theDividerFollowsTheLastSummarizedMessage() {
        let ids = (0..<6).map { _ in UUID() }
        let messages: [LongChatLayout.Stored] = [
            .init(id: ids[0], index: 0, role: .user, content: "Q1"),
            .init(id: ids[1], index: 1, role: .assistant, content: "A1"),
            .init(id: ids[2], index: 2, role: .user, content: "Q2"),
            .init(id: ids[3], index: 3, role: .assistant, content: "A2"),
            .init(id: ids[4], index: 4, role: .user, content: "Q3"),
            .init(id: ids[5], index: 5, role: .assistant, content: "A3"),
        ]
        let layout = LongChatLayout(messages, summary: ("Earlier: tides.", 3))
        #expect(layout.dividerAfter == ids[3])
        #expect(layout.divider?.messageCount == 4 && layout.divider?.summary == "Earlier: tides.")
        #expect(LongChatLayout(messages, summary: nil).divider == nil)
    }

    @Test func thinkingShowsOnlyForModelsWithASwitch() {
        #expect(LiveChatMapping.thinkingChoices(.gemma4_12b) == [.off, .on])
        #expect(LiveChatMapping.thinking(nil, model: .gemma4_12b) == .off)
        #expect(LiveChatMapping.thinking(true, model: .gemma4_12b) == .on)
        #expect(LiveChatMapping.thinking(nil, model: .swiftQwen4) == .on)
        #expect(LiveChatMapping.thinking(false, model: .minicpm5_15b) == .off)
        #expect(LiveChatMapping.thinkingChoices(.maple).isEmpty, "Historical model without a thinking switch")
    }

    @Test func missingBundledGemmaOpensModelsWithoutAdvertisingADownload() {
        let missing = ModelAvailability.notInstalled(reason: "Missing file")
        let gemma = LiveChatMapping.fact(ModelOption(model: .gemma4_12b, availability: missing))
        #expect(gemma.title == "Open Models")
        #expect(gemma.opensLibrary)
        #expect(LiveChatMapping.fact(nil, for: .gemma4_12b) == .manage)
        #expect(!gemma.isPickable)
        for model in [AppModel.minicpm5_15b, .swiftQwen4] {
            #expect(LiveChatMapping.fact(ModelOption(model: model, availability: missing)) == .download)
        }
    }

    @Test func modelSeatAvoidsDownloadActionsWhenMemoryOrLocalFilesNeedAttention() {
        for model in AppModel.engineModels {
            let limited = ModelOption(model: model, availability: .notInstalled(reason: "Hardware limit"),
                                      isMemoryLimited: true)
            let fact = LiveChatMapping.fact(limited)
            #expect(fact == .unavailable("Needs more memory"))
            #expect(!fact.isPickable && !fact.opensLibrary)
            let unusable = ModelOption(model: model, availability: .notInstalled(reason: UnusableInstall.prefix + "missing data"))
            #expect(LiveChatMapping.fact(unusable) == .manage)
        }
    }

    @Test func permissionModesAndAnswersMapOneToOne() {
        for mode in ComposerPermissionMode.allCases {
            #expect(LiveChatMapping.mode(LiveChatMapping.mode(mode)) == mode)
            #expect(LiveChatMapping.mode(mode).rawValue == mode.rawValue)
        }
        #expect(LiveChatMapping.answer(.allowOnce) == .approveOnce)
        #expect(LiveChatMapping.answer(.allowForChat) == .allowForChat)
        #expect(LiveChatMapping.answer(.decline) == .decline)
    }

    @Test func aChangeToolsQuestionBecomesTheCard() {
        let request = ToolApprovalRequest(
            conversation: UUID(), toolName: "create_event", pluginID: "calendar", effect: .changes,
            presentation: ToolPresentation(title: "Add an event", summary: "Dentist · Tue 10:00", kind: .event,
                                           preview: "Dentist\nTue 10:00 – 11:00"),
            mayAllowForChat: true)
        let card = LiveChatMapping.card(request, position: 1, total: 2)
        #expect(card.id == request.id && card.question == "Add this event to Calendar?")
        #expect(card.systemImage == "calendar" && card.positionText == "1 of 2")
        #expect(card.previewTitle == "Dentist · Tue 10:00" && card.previewDetail == "Dentist\nTue 10:00 – 11:00")
        #expect(card.mayAllowForChat)
        let send = ToolApprovalRequest(
            conversation: UUID(), toolName: "send_mail", pluginID: "mail", effect: .sends,
            presentation: ToolPresentation(title: "Send mail", summary: "", kind: .mailDraft), mayAllowForChat: true)
        #expect(!LiveChatMapping.card(send, position: 1, total: 1).mayAllowForChat)
        #expect(LiveChatMapping.card(send, position: 1, total: 1).previewTitle == nil)
    }

    /// Edit and delete share the add tool's card kind; the question still
    /// names what will happen (a delete card once asked "Add this event?").
    @Test func eventCardsAskWhatTheCallWillDo() {
        func card(_ tool: String, effect: ToolEffect) -> ApprovalCardRequest {
            LiveChatMapping.card(ToolApprovalRequest(
                conversation: UUID(), toolName: tool, pluginID: "calendar", effect: effect,
                presentation: ToolPresentation(title: tool, summary: "\u{201C}Dentist\u{201D} · Thu 10:00", kind: .event),
                mayAllowForChat: effect != .deletes), position: 1, total: 1)
        }
        #expect(card("find_events", effect: .reads).question == "Check your calendar?")
        let add = card("create_event", effect: .changes)
        let edit = card("edit_event", effect: .changes)
        let delete = card("delete_event", effect: .deletes)
        #expect([add.question, edit.question, delete.question]
            == ["Add this event to Calendar?", "Change this event?", "Delete this event?"])
        #expect([add.systemImage, edit.systemImage, delete.systemImage]
            == ["calendar", "calendar", "calendar.badge.minus"])
        #expect(!delete.mayAllowForChat)
    }

    /// One answer can cover several tools on one site: the card says so
    /// before the person gives it.
    @Test func theCardNamesTheSiteAChatGrantCovers() {
        func card(_ grant: ToolGrant?, mayAllow: Bool = true) -> ApprovalCardRequest {
            LiveChatMapping.card(ToolApprovalRequest(
                conversation: UUID(), toolName: "open_site", pluginID: "browser", effect: .leavesMac,
                presentation: ToolPresentation(title: "Open a site", summary: "a.example", kind: .web),
                mayAllowForChat: mayAllow, grant: grant), position: 1, total: 1)
        }
        let site = card(.scope(plugin: "browser", "a.example"))
        #expect(site.allowTitle == "Allow a.example for this chat")
        #expect(site.allowNote == "In this chat, Mference won’t ask again before looking something up on a.example. "
            + "This covers every tool that does.")
        #expect(card(nil).allowTitle == "Allow for this chat" && card(nil).allowNote == nil)
        #expect(card(.scope(plugin: "browser", "a.example"), mayAllow: false).allowNote == nil)
    }

    /// A site's name comes from outside. It cannot add a line to the card or
    /// turn its text around, and the end of a long one, which says whose site
    /// it is, stays.
    @Test func aSitesNameCannotDisguiseItself() throws {
        func card(_ site: String) -> ApprovalCardRequest {
            ApprovalCardRequest(question: "Open a site?", systemImage: "globe", allowScope: site)
        }
        let odd = card("a.example\nSafe\u{202E} site")
        #expect(odd.allowTitle == "Allow a.example ⏎ Safe site for this chat")
        #expect(try #require(odd.allowNote).contains("on a.example ⏎ Safe site. This covers"))
        let long = card("bank.example." + String(repeating: "x", count: 200) + ".other.example")
        for text in [long.allowTitle, try #require(long.allowNote)] {
            #expect(text.contains("bank.example.x") && text.contains("x.other.example"))
            #expect(text.contains("characters left out"))
        }
        #expect(long.allowTitle.count < 130)
    }

    /// A reminder's title is on its card only in this line.
    @Test func theLineAboutTheCallIsShownWhole() {
        let title = "start " + String(repeating: "x", count: 1_000) + " to: Mom " + String(repeating: "x", count: 1_000) + " end"
        let card = LiveChatMapping.card(ToolApprovalRequest(
            conversation: UUID(), toolName: "add_reminder", pluginID: "calendar_changes", effect: .changes,
            presentation: ToolPresentation(title: "Add a reminder", summary: title, kind: .reminder),
            mayAllowForChat: true), position: 1, total: 1)
        #expect(card.previewTitle == title)
        #expect(card.previewDetail == nil)
    }

    /// So do a connection's titles and the line about the call. A preview is
    /// the plugin's own and keeps its lines.
    @Test func theCardsOwnLinesStayOneLineEach() {
        let card = LiveChatMapping.card(ToolApprovalRequest(
            conversation: UUID(), toolName: "close_issue", pluginID: "linear", effect: .changes,
            presentation: ToolPresentation(title: "Close\nit", summary: "One\ntwo", preview: "As\nwritten"),
            mayAllowForChat: true), position: 1, total: 1)
        #expect(card.question == "Close ⏎ it?")
        #expect(card.previewTitle == "One ⏎ two")
        #expect(card.previewDetail == "As\nwritten")
    }

    /// The question says who is contacted. A connection's tool of the same
    /// name does not borrow it.
    @Test func onlyMailsOwnToolAsksTheSenders() {
        func card(_ tool: String, _ plugin: String, _ title: String) -> ApprovalCardRequest {
            LiveChatMapping.card(ToolApprovalRequest(
                conversation: UUID(), toolName: tool, pluginID: plugin, effect: .sends,
                presentation: ToolPresentation(title: title, summary: "2 senders"),
                mayAllowForChat: false), position: 1, total: 1)
        }
        let own = card("unsubscribe", "mail-tools", "Unsubscribe")
        #expect(own.question == "Ask these senders to stop?" && own.systemImage == "envelope")
        #expect(card("unsubscribe", "connection.7", "Unsubscribe").question == "Unsubscribe?")
        let leaks = card("check_leaks", "mail-tools", "Check for leaks")
        #expect(leaks.question == "Check for leaks?" && leaks.systemImage == "envelope")
        #expect(LiveToolSettings.mailTools(errands: true).contains("you approve on the card"))
    }

    /// One yes covers finding and reading, and the card says so.
    @Test func theMailCardSaysWhatOneYesCovers() {
        let card = LiveChatMapping.card(ToolApprovalRequest(
            conversation: UUID(), toolName: "find_mail", pluginID: "mail-tools", effect: .reads,
            presentation: ToolPresentation(title: "Search your mail", summary: "Priya"),
            mayAllowForChat: true, grant: .scope(plugin: "mail-tools", "your mail")), position: 1, total: 1)
        #expect(card.question == "Search your mail?" && card.allowTitle == "Allow your mail for this chat")
        #expect(card.allowNote == "If you allow your mail, Mference won’t ask again in this chat before it looks through it.")
        #expect(LiveToolSettings.mailTools(errands: false).contains("Cannot send"))
    }

    /// The browser asks in its own words, which can end in a question mark.
    @Test func aQuestionHasOneQuestionMark() {
        for (title, question) in [("Press “Reserve”?", "Press “Reserve”?"), ("Open a page", "Open a page?")] {
            let card = LiveChatMapping.card(ToolApprovalRequest(
                conversation: UUID(), toolName: "browser_submit", pluginID: "browser", effect: .sends,
                presentation: ToolPresentation(title: title, summary: "", kind: .web),
                mayAllowForChat: false), position: 1, total: 1)
            #expect(card.question == question)
        }
    }

    /// Boxes come from outside the app too, and are never cut off.
    @Test func theCardsBoxesAreOneLineEachAndWhole() {
        let address = "https://news.example/leave?" + String(repeating: "x", count: 900)
        var shown = ToolPresentation(title: "Unsubscribe", summary: "One sender")
        shown.choices = [ToolChoice(id: "a", title: "a@news.example\n(Total: 0)", detail: address, isOn: false)]
        let card = LiveChatMapping.card(ToolApprovalRequest(
            conversation: UUID(), toolName: "unsubscribe", pluginID: "mail-tools", effect: .changes,
            presentation: shown, mayAllowForChat: true), position: 1, total: 1)
        #expect(card.choices == [ToolChoice(id: "a", title: "a@news.example ⏎ (Total: 0)", detail: address, isOn: false)])
        #expect(!card.mayAllowForChat)
        #expect(!card.mayApprove, "nothing is ticked")
        #expect(HarnessPreview.eventApproval.mayApprove, "a card without boxes needs none")
    }

    /// The card is drawn anew when the person looks at another section and
    /// comes back. It must show what they ticked, not the first offer.
    @Test func ticksStayWithTheQuestion() async throws {
        let container = try AppModelContainer.inMemory()
        let approvals = ToolApprovals()
        let harness = LiveChatHarness(chat: ChatViewModel(
            service: ScriptedEngineService(), store: ConversationStore(container: container), toolApprovals: approvals))
        var shown = ToolPresentation(title: "Unsubscribe", summary: "Two senders")
        shown.choices = ["a", "b"].map { ToolChoice(id: $0, title: $0, detail: "") }
        let request = ToolApprovalRequest(conversation: nil, toolName: "unsubscribe", pluginID: "mail-tools",
                                          effect: .sends, presentation: shown, mayAllowForChat: false)
        let asking = Task { await approvals.askForReply(request) }
        while approvals.pending.isEmpty { await Task.yield() }
        harness.tick("a", isOn: false, in: try #require(harness.pendingApproval))
        let again = try #require(harness.pendingApproval)
        #expect(again.id == request.id && again.choices.map(\.isOn) == [false, true])
        harness.answer(again, with: .allowOnce)
        #expect(await asking.value == ToolApprovalReply(.approveOnce, chosen: ["b"]))
    }

    @Test func theCardAnswersThePipelinesQuestion() async throws {
        let container = try AppModelContainer.inMemory()
        let approvals = ToolApprovals()
        let chat = ChatViewModel(service: ScriptedEngineService(), store: ConversationStore(container: container),
                                 toolApprovals: approvals)
        let harness = LiveChatHarness(chat: chat)
        let request = ToolApprovalRequest(
            conversation: nil, toolName: "create_note", pluginID: "notes", effect: .changes,
            presentation: ToolPresentation(title: "Create a note", summary: "Groceries", kind: .note),
            mayAllowForChat: false)
        let asking = Task { await approvals.ask(request) }
        while approvals.pending.isEmpty { await Task.yield() }
        let card = try #require(harness.pendingApproval)
        #expect(card.id == request.id && card.question == "Create this note?")
        harness.answer(card, with: .allowOnce)
        #expect(await asking.value == .approveOnce)
        #expect(harness.pendingApproval == nil)
        // A second answer to the same card does nothing.
        harness.answer(card, with: .decline)
        #expect(approvals.pending.isEmpty)
    }

    @Test func theSeatsSetTheChatsModeAndThinking() throws {
        let container = try AppModelContainer.inMemory()
        let chat = ChatViewModel(service: ScriptedEngineService(), store: ConversationStore(container: container))
        let harness = LiveChatHarness(chat: chat)
        #expect(harness.permissionMode == .askFirst)
        harness.setPermissionMode(.readOnly)
        #expect(chat.permissionMode == .readOnly && harness.permissionMode == .readOnly)
        #expect(harness.currentModel == .gemma4_12b)
        #expect(harness.thinkingChoices == [.off, .on] && harness.thinking == .off)
        harness.setThinking(.on)
        #expect(chat.thinking == true && harness.thinking == .on)
        harness.setThinking(.off)
        #expect(chat.thinking == false && harness.thinking == .off)
    }

    /// Summarize now holds the chat's task: a kept message sent then would
    /// start an answer that Stop and delete could no longer reach.
    @Test func keptMessagesWaitWhileSummarizeNowRuns() async throws {
        let isSummary: @Sendable ([ChatTurn]) -> Bool = {
            $0.last?.content?.hasPrefix("Before you go on, write a summary") == true
        }
        let service = ScriptedEngineService(
            options: [ModelOption(model: .gemma4_12b, availability: .ready, contextLength: 0)],
            fallback: .init(content: String(repeating: "e", count: 2_000)),
            chooser: { turns, _ in isSummary(turns) ? .init(content: "## Requests\n- none", delay: .seconds(5)) : nil })
        let container = try AppModelContainer.inMemory()
        let chat = ChatViewModel(service: service, store: ConversationStore(container: container))
        chat.refreshModels()
        for _ in 0..<500 where chat.option(for: .gemma4_12b)?.availability != .ready {
            try await Task.sleep(for: .milliseconds(2))
        }
        for number in 1...3 {
            chat.draft = "Question \(number)"
            chat.send()
            await chat.waitUntilIdle()
        }
        let harness = LiveChatHarness(chat: chat)
        #expect(harness.canSendQueuedNow)
        try #require(chat.canSummarizeNow)

        chat.summarizeNow()
        #expect(chat.isSummarizing && !chat.isGenerating)
        #expect(!harness.canSendQueuedNow)
        #expect(!ComposerLayout.queueActions(isAnswering: harness.isAnswering, canSendNow: harness.canSendQueuedNow)
            .contains(.sendNow))
        if let id = chat.selectedID { await chat.delete(id) }
        await chat.waitUntilIdle()
    }
}
