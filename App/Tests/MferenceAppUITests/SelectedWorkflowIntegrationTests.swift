import Foundation
@testable import MferenceAppCore
@testable import MferenceAppUI
import SwiftData
import SwiftUI
import Testing

/// Exercise selection, prompt assembly and editable output together. The
/// backend only echoes a generated tag. This test does not grade answer quality.
@MainActor @Suite struct SelectedWorkflowIntegrationTests {
    @Test func customQuestionAndNextAskStaySeparateFromUnsentEdits() async throws {
        let engine = ScriptedEngineService(fallback: .init(content: "Tuesday [1]."))
        let flow = SelectedReview(engine: engine, model: .gemma4_12b, store: .privateSession)
        flow.addText("Review on Tuesday. Delivery on Friday.")
        let question = Binding(get: { flow.question }, set: { flow.question = $0 })
        let picker = SelectedWorkflowPicker(question: question, sources: flow.sources)
        let original = "When is the review?"
        flow.question = original
        picker.choose(.meetingFollowUp)
        picker.removeStarter()
        #expect(flow.question == original)
        #expect(engine.requests.isEmpty)
        await flow.ask()
        try #require(flow.answer == "Tuesday [1].")
        flow.editAnswer()
        let editor = SelectedWorkflowDraft(text: Binding(get: { flow.draft }, set: { flow.draft = $0 }))
        editor.text += "\nPrivate change"
        #expect(!flow.isSaved && !flow.canAsk)
        flow.endEditing()
        #expect(flow.answer == "Tuesday [1]." && flow.question == original)
        flow.question = "When is delivery?"
        #expect(flow.answer.isEmpty && engine.requests.count == 1)
        await flow.ask()
        try #require(engine.requests.count == 2)
        let prompt = try #require(engine.requests.last?.turns.last?.content)
        #expect(prompt.hasSuffix(flow.question))
        #expect(!prompt.contains("Private change"))
        flow.close()
        #expect(flow.draft.isEmpty && flow.question.isEmpty && flow.sources.isEmpty)
    }

    @Test func generatedSelectionsReachEveryStarterAndReopenWithoutLiveReferences() async throws {
        let id = UUID().uuidString
        let excluded = UUID().uuidString
        let now = Date(timeIntervalSince1970: 1_800_000_000)
        let app = AppServices.preview()
        let permissions = FakePermissionBroker(states: [.fullDiskAccess: .granted, .calendar: .granted])
        let event = CalendarEvent(id: "visit", title: "Delivery \(id)", start: now, end: now.addingTimeInterval(300))
        let calendar = CalendarWeekModel(service: InMemoryCalendarService(events: [event]),
                                         store: PlannerStore(url: nil), now: { now })
        await calendar.load()
        let events = await SelectedContextPicker.eventInputs(calendar, permissions: permissions)
        let visit = try #require(events.first)

        let mail = MailMessageSummary(rowID: 1, messageID: id, senderName: "Sender",
            senderAddress: "sender@fixture.invalid", subject: "Delivery request",
            snippet: excluded, date: now, isRead: true, mailbox: .init(url: "imap://example/INBOX"))
        let inbox = InMemoryMailSource(messages: [mail], bodies: [id: MailBody(text: "Confirm the slot for \(id)")])
        let apple = AppleServices.preview(engine: app.engine, container: app.modelContainer, mail: inbox)
        await apple.mail.load()
        await apple.mail.open(mail)
        let selectedMail = await SelectedContextPicker.mailInput(apple.mail, permissions: permissions)
        let message = try #require(selectedMail)

        let notes = app.notes
        let meeting = try notes.createNote(kind: .meeting, title: "Delivery review")
        let recording = NoteRecording(startedAt: now)
        notes.context.insert(recording)
        meeting.recording = recording
        recording.segments = [
            TranscriptSegment(track: .call, start: 0, end: 1, speakerID: "a", text: excluded, isFinal: true),
            TranscriptSegment(track: .call, start: 1, end: 3, speakerID: "a", text: "Freight \(id)", isFinal: true)
        ]
        try notes.transcriptDidChange(in: meeting)
        let segments = try await notes.reviewExcerpts("freight")
        let hit = try #require(segments.first)
        let transcript = try #require(SelectedContextPicker.noteInput(hit, in: notes))
        _ = try notes.createNote(body: [.paragraph(runs: [TextRun("\(excluded)\nStatus \(id)")])])
        let lines = try await notes.reviewExcerpts("status")
        let line = try #require(lines.first)
        let note = try #require(SelectedContextPicker.noteInput(line, in: notes))

        let directory = URL.temporaryDirectory.appending(path: UUID().uuidString)
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: false)
        defer { try? FileManager.default.removeItem(at: directory) }
        let sheet = directory.appending(path: "Quote.csv")
        let order = directory.appending(path: "Order.txt")
        try Data("Tag,Units\n\(id),37".utf8).write(to: sheet)
        try Data("Order \(id) covers 42 units".utf8).write(to: order)
        let store = SelectedDraftStore(url: directory.appending(path: "review.json"))
        for starter in SelectedWorkflow.allCases {
            let engine = ScriptedEngineService(chooser: { turns, options in
                guard let prompt = turns.last?.content, prompt.contains(id), !prompt.contains(excluded),
                      options.tools.isEmpty else { return .init(content: "Invalid selection") }
                return .init(content: "\(id) [1]")
            })
            let flow = SelectedReview(engine: engine, model: .gemma4_12b, store: store)
            switch starter {
            case .meetingFollowUp: flow.add(transcript); flow.add(visit)
            case .inbox: flow.add(message); flow.add(visit)
            case .project: flow.add(note); flow.add(transcript)
            case .compare: await flow.addFiles([sheet, order])
            }
            try #require(flow.sources.count == 2)
            let question = Binding(get: { flow.question }, set: { flow.question = $0 })
            SelectedWorkflowPicker(question: question, sources: flow.sources).choose(starter)
            flow.question += "\nCheck shipment \(id)."
            await flow.ask()
            let request = try #require(engine.requests.first)
            let prompt = try #require(request.turns.last?.content)
            #expect(prompt.hasSuffix(flow.question))
            #expect(prompt.contains(starter.question))
            #expect(!prompt.contains(excluded))
            for source in flow.excerpts { #expect(prompt.contains(source.text)) }
            #expect(flow.answer == "\(id) [1]")
            flow.editAnswer()
            flow.draft += "\nEdited by reviewer"
            flow.save()
            let edited = flow.draft
            let copies = flow.excerpts
            flow.close()
            let reopened = SelectedReview(engine: engine, model: .gemma4_12b, store: store)
            reopened.reopen()
            #expect(reopened.draft == edited)
            #expect(reopened.sources.isEmpty && reopened.archivedSources == copies)
            #expect(engine.requests.count == 1)
            reopened.forget()
            #expect(!store.hasFile)
        }
    }
}
