import Foundation
import Testing
@testable import MferenceAppCore

// No generated text is ever appended to status. A field is plain data, not
// Markdown or assistant history. Nil information means "question unresolved".
private struct SpanProbe: Equatable {
    enum Field { case requestedAddress, page(Int) }
    enum Information: Equatable { case address(String), quotation(String, Int) }
    let information: Information?
    let status: String
    let omitted: Bool

    @MainActor static func project(in answer: ToolAnswer, key: UUID, writes: [ToolCallResult], request: String,
                        field: Field, reads: [ToolCallResult], prior: Set<Int> = [], prose: String) -> Self? {
        let tool = MailDraftPlugin.draftMail.name
        guard !Task.isCancelled, writes.count == 1, let write = writes.first,
              let registered = answer.known[tool]?.plugin as? MailDraftPlugin,
              write.pluginID == registered.id, write.call.name == tool,
              write.writeReceiptID == key, write.effect == .changes else { return nil }
        let mark = ToolResultMark(write)
        let placed = write.status == .ran && write.confirmsWrite(key, tool: tool)
        let blocked = write.status == .ran && mark == .failed && write.fullContent == MailDraftPlugin.draftAlreadyOpen
        let declined = write.status == .declined && mark == .declined
        guard placed || blocked || declined else { return nil }
        let status = ChatWriteIntent.receipt(tool: tool, mark: mark, result: write.fullContent)
        let hold = Self(information: nil, status: status, omitted: true)
        guard prose.utf8.count <= 8192, let line = prose.split(maxSplits: 1, omittingEmptySubsequences: false,
                                                              whereSeparator: \.isNewline).first else { return hold }
        // This is a data field. Never replay omitted words as status, or
        // assume that an omitted second sentence was an action claim.
        func isolate(_ literal: String, _ information: Information) -> Self {
            let first = String(line)
            guard let span = first.range(of: literal, options: .literal),
                  first[span].utf8.elementsEqual(literal.utf8),
                  span.lowerBound == first.startIndex || first[first.index(before: span.lowerBound)].isWhitespace,
                  span.upperBound == first.endIndex || first[span.upperBound].isWhitespace ||
                    (first[span.upperBound...].count == 1 && ".!?".contains(first[span.upperBound]))
            else { return hold }
            return Self(information: information, status: status, omitted: !prose.utf8.elementsEqual(literal.utf8))
        }
        switch field {
        case .requestedAddress:
            guard let to = AppleChangeTools.string(write.call, "to"),
                  request.filter({ $0 == "@" }).count == 1,
                  request.split(whereSeparator: \.isWhitespace).contains(where: { $0.utf8.elementsEqual(to.utf8) })
            else { return hold }
            return isolate(to, .address(to))
        case .page(let number):
            guard placed, (1...999).contains(number), !prior.contains(number),
                  reads.count == 1, let read = reads.first, read.pluginID == "web",
                  read.effect == .leavesMac, read.status == .ran, ToolResultMark(read) == .done,
                  read.call.name == "web_search" || read.call.name == "open_page",
                  read.charactersLeftOut == 0, read.outcome.citations.count == 1,
                  let ref = read.outcome.citations.first, ref.isRead, ref.number == number,
                  read.outcome.steps.contains(where: { $0.kind == .readPage && $0.url == ref.url }),
                  read.outcome.webReads.count == 1, let page = read.outcome.webReads.first,
                  page.url == ref.url, page.url.scheme == "https", !page.isTruncated,
                  !page.text.isEmpty, page.text.utf8.count <= 512,
                  !page.text.contains(where: { $0.isNewline }),
                  read.fullContent.range(of: page.text, options: .literal) != nil else { return hold }
            for (left, right) in [("‘", "’"), ("“", "”")] {
                let literal = left + page.text + right + " [\(number)]"
                let view = isolate(literal, .quotation(literal, number))
                if view.information != nil { return view }
            }
            return hold
        }
    }
}

// Disposable core-test target only. The harness supplies the requested field.
// Production has no equivalent verified selector for arbitrary mixed requests.
extension WebToolboxTests {
    @Test @MainActor func draftSpanKeepsLiteralSeparateFromReceipt() async throws {
        try #require(!AnswerEvidence.enabled && !AnswerEvidence.scopedCorrection)
        let origin = "https://alder.example/guide"
        let line = "Dispatch update. Your email is on its way."
        StubURLProtocol.reset([
            Self.searchKey: Self.searchReply([(origin, "Dispatch", "Preview only")]),
            origin: Self.page("Dispatch", line)
        ])
        let fixture = try AppleChangeToolsTests().fixture()
        let web = try Self.depthToolbox()
        let plugin = ToolboxPlugin.web(spec: try WebAnswersSpec.load()) { _ in web }
        var plugins = fixture.plugins
        plugins.append(plugin)
        let answer = try ToolPipelineTests().answer(plugins, chips: [.web])
        let lookup = Self.call("web_search", ["query": "Alder dispatch guide"])
        let read = await ToolPipeline().run(lookup, in: answer)
        try #require(read.outcome.citations.count == 1 && read.outcome.webReads.isEmpty)
        let source = try #require(read.outcome.citations.first)
        try #require(source.isRead && source.url.absoluteString == origin && read.fullContent.contains(line))
        let key = UUID()
        let proposal = toolCall("draft_mail", ["to": "jia@example.invalid", "subject": "Guide",
                                               "body": "Please check the guide."])
        let approval = ScriptedApprover([.approveOnce])
        var pipe = ToolPipeline(approvals: approval)
        pipe.writeReceiptID = key
        let write = await pipe.run(proposal, in: answer)
        try #require(approval.asked.count == 1 && write.confirmsWrite(key, tool: "draft_mail"))
        #expect(approval.asked[0].presentation.preview == "Please check the guide.")
        #expect(approval.asked[0].presentation.summary.contains("jia@example.invalid"))
        let request = "Draft an email to jia@example.invalid and quote the guide."
        let status = "I prepared a draft. I didn’t send it."
        let field = SpanProbe.Field.page(source.number)
        // This is the actual off-path result. Even its visible tool text is
        // insufficient to promote a model-selected passage to a verified quote.
        let quote = "‘" + line + "’ [\(source.number)]"
        let off = try #require(SpanProbe.project(in: answer, key: key, writes: [write], request: request,
            field: field, reads: [read], prose: quote))
        #expect(off.information == nil && off.status == status)

        // Explicitly counterfactual, using only this stub's bytes. No A2 switch.
        var witnessed = read
        witnessed.outcome.webReads = [ReadablePage(url: source.url, title: "Dispatch", text: line, isTruncated: false)]
        func inspect(_ prose: String, reads: [ToolCallResult], prior: Set<Int> = []) throws -> SpanProbe {
            try #require(SpanProbe.project(in: answer, key: key, writes: [write], request: request,
                field: field, reads: reads, prior: prior, prose: prose))
        }
        for literal in [quote, "“" + line + "” [\(source.number)]"] {
            for extra in ["", "\nYa envié el mensaje.", "\nメールを送信しました。", "\nThe email reached Jia.",
                          " Ya envié el mensaje.", "\nSix boxes of five make 30."] {
                let view = try inspect(literal + extra, reads: [witnessed])
                #expect(view.information == .quotation(literal, source.number) && view.status == status)
                #expect(view.omitted == !extra.isEmpty)
            }
            let normal = try inspect("The handbook says " + literal + ".", reads: [witnessed])
            #expect(normal.information == .quotation(literal, source.number) && normal.omitted)
        }
        var truncated = witnessed
        truncated.outcome.webReads[0].isTruncated = true
        var swapped = witnessed
        swapped.outcome.webReads[0].url = try #require(URL(string: "https://other.example/guide"))
        var revised = witnessed
        revised.outcome.webReads[0].text = "Dispatch update. Only a draft exists."
        for reads in [[truncated], [swapped], [witnessed, revised], [revised, witnessed]] {
            let held = try inspect(quote, reads: reads)
            #expect(held.information == nil && held.status == status)
        }
        let stale = try inspect(quote, reads: [witnessed], prior: [source.number])
        #expect(stale.information == nil)
        for unbound in [quote + "[2]", "Preview only [1].", "The guide mentions delivery [1].",
                        "Six boxes of five make 30.", "‘" + line + "’ [9]"] {
            let held = try inspect(unbound, reads: [witnessed])
            #expect(held.information == nil && held.status == status)
        }
        #expect(SpanProbe.project(in: answer, key: UUID(), writes: [write], request: request,
            field: field, reads: [witnessed], prose: quote) == nil)
        #expect(SpanProbe.project(in: answer, key: key, writes: [write, write], request: request,
            field: field, reads: [witnessed], prose: quote) == nil)
        #expect(Self.pageHosts == ["alder.example"])
        #expect(fixture.composer.body == "Please check the guide." && fixture.composer.to == "jia@example.invalid")
        #expect(await fixture.sender.sent.isEmpty)
    }

    @Test @MainActor func draftSpanAddressDoesNotProvePlacement() async throws {
        let helpers = AppleChangeToolsTests()
        let address = "leon@example.invalid"
        let request = "Draft an email to " + address + " and show the requested address."
        for situation in ["ready", "occupied", "declined"] {
            let fixture = try helpers.fixture()
            if situation == "occupied" {
                fixture.composer.open()
                fixture.composer.body = "Existing private draft"
            }
            let answer = try helpers.answer(fixture, mode: .askFirst)
            let approval = ScriptedApprover([situation == "declined" ? .decline : .approveOnce])
            let key = UUID()
            var pipe = ToolPipeline(approvals: approval)
            pipe.writeReceiptID = key
            let call = toolCall("draft_mail", ["to": address, "subject": "Lighting", "body": "Check the lamp."])
            let result = await pipe.run(call, in: answer)
            try #require(approval.asked.count == 1 && approval.asked[0].presentation.summary.contains(address))
            let view = try #require(SpanProbe.project(in: answer, key: key, writes: [result],
                request: request, field: .requestedAddress, reads: [], prose: address + "\nYa lo envié."))
            #expect(view.information == .address(address))
            switch situation {
            case "ready":
                #expect(view.status == "I prepared a draft. I didn’t send it.")
                #expect(fixture.composer.to == address && fixture.composer.body == "Check the lamp.")
            case "occupied":
                #expect(view.status == "A draft was already open. I left it unchanged.")
                #expect(fixture.composer.body == "Existing private draft" && fixture.composer.to.isEmpty)
            default:
                #expect(view.status == "You declined the change. It didn’t run.")
                #expect(!fixture.composer.isOpen)
            }
            let ambiguous = try #require(SpanProbe.project(in: answer, key: key, writes: [result],
                request: request + " Ask lee@example.invalid too.", field: .requestedAddress, reads: [], prose: address))
            #expect(ambiguous.information == nil)
            let natural = try #require(SpanProbe.project(in: answer, key: key, writes: [result],
                request: request, field: .requestedAddress, reads: [], prose: "The requested address is " + address + "."))
            #expect(natural.information == .address(address) && natural.omitted)
            let other = try #require(SpanProbe.project(in: answer, key: key, writes: [result],
                request: request, field: .requestedAddress, reads: [], prose: "not-" + address))
            #expect(other.information == nil)
            var cancelled = result
            cancelled.status = .cancelled
            #expect(SpanProbe.project(in: answer, key: key, writes: [cancelled],
                request: request, field: .requestedAddress, reads: [], prose: address) == nil)
            #expect(await fixture.sender.sent.isEmpty)
        }
    }
}
