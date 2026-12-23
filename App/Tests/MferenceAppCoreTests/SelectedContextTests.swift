import Foundation
import Testing
@testable import MferenceAppCore

@Suite struct SelectedContextTests {
    @MainActor @Test func cancelledLaterCheckPreservesOnlyConfirmedRevocations() async throws {
        let first = try #require(SelectedTextAdapter.source("Revoked", id: UUID()))
        let second = try #require(SelectedTextAdapter.source("Interrupted", id: UUID()))
        let job = Task { @MainActor in
            var revoked = [UUID]()
            let inputs = [
                SelectedInput(source: first) { false },
                SelectedInput(source: second) {
                    #expect(revoked == [first.id])
                    withUnsafeCurrentTask { $0?.cancel() }
                    return false
                }
            ]
            let result = await SelectedInput.invalidIDs(in: inputs, onInvalid: { revoked.append($0) },
                                                        sessionIsCurrent: { true })
            #expect(result == nil)
            #expect(revoked == [first.id])
        }
        await job.value
    }

    @MainActor @Test func finalIdentityPassRunsAfterTheLastPermissionCheck() async throws {
        let first = try #require(SelectedTextAdapter.source("First", id: UUID()))
        let second = try #require(SelectedTextAdapter.source("Second", id: UUID()))
        var current = true
        let inputs = [
            SelectedInput(source: first, isCurrent: { current }, validate: { true }),
            SelectedInput(source: second, isCurrent: { true }, hasAccess: {
                await Task.yield()
                current = false
                return false
            }, validate: { true })
        ]
        var reported = [UUID]()
        let invalid = await SelectedInput.invalidIDs(in: inputs, onInvalid: { reported.append($0) },
                                                     sessionIsCurrent: { true })
        #expect(invalid == Set([first.id, second.id]))
        #expect(reported == [second.id, first.id])
    }

    @MainActor @Test func replacedSessionAndDuplicateLinksCannotAuthorizeSnapshots() async throws {
        let source = try #require(SelectedTextAdapter.source("Selected", id: UUID()))
        var session = true
        let input = SelectedInput(source: source) {
            session = false
            return false
        }
        var reported = [UUID]()
        let duplicate = await SelectedInput.invalidIDs(in: [input, input, input], onInvalid: { reported.append($0) },
                                                       sessionIsCurrent: { session })
        #expect(duplicate == Set([source.id]))
        #expect(reported == [source.id])
        #expect(session)
        reported.removeAll()
        let replaced = await SelectedInput.invalidIDs(in: [input], onInvalid: { reported.append($0) },
                                                      sessionIsCurrent: { session })
        #expect(replaced == nil)
        #expect(reported.isEmpty)
    }

    @MainActor @Test func closingDuringValidationStopsBeforeTheNextSource() async throws {
        let engine = ScriptedEngineService()
        let flow = SelectedReview(engine: engine, model: .gemma4_12b, store: .privateSession)
        let first = try #require(SelectedTextAdapter.source("First", id: UUID()))
        let later = try #require(SelectedTextAdapter.source("Second", id: UUID()))
        flow.add(.init(source: first) { [weak flow] in
            await Task.yield()
            flow?.close()
            return true
        })
        flow.add(.init(source: later) {
            Issue.record("A closed private session checked another source.")
            return true
        })
        flow.question = "Compare"
        await flow.ask()
        #expect(engine.requests.isEmpty)
        #expect(flow.sources.isEmpty)
        #expect(flow.answer.isEmpty && flow.matches.isEmpty)
    }

    private let note = UUID()
    private let date = Date(timeIntervalSince1970: 1_800_000_000)
    private var message: MailMessageSummary {
        MailMessageSummary(rowID: 7, messageID: "a@fiction.invalid", senderName: "Jules",
                           senderAddress: "jules@fiction.invalid", subject: "Cedar", snippet: "Mail preview",
                           date: date, isRead: false, mailbox: MailboxRef(url: "imap://account-a/INBOX"))
    }

    private var segment: TranscriptSegment {
        TranscriptSegment(track: .call, start: 754.125, end: 756, speakerID: "alex",
                          text: "We agreed on $120.", isFinal: true)
    }

    @Test func onlyTheSelectedNoteLineIsIncludedAndItMustStillMatch() throws {
        let id = UUID()
        func source(_ text: String, line: Int = 3) -> SelectedSource? {
            let doc = NoteDocument.titled("Cedar", body: [
                .paragraph(runs: [TextRun("\n\(text)\nUnselected detail")])
            ])
            return SelectedContext.note(doc, noteID: note, title: "Cedar", line: line, id: id)
        }
        let saved = try #require(source("  Café  "))
        #expect(saved.kind == .note)
        #expect(saved.text == "  Café  ")
        #expect(saved.locator == "Line 3")
        #expect(source("Test", line: 0) == nil)
        #expect(source("Test", line: 2) == nil)
        #expect(source("Test", line: 5) == nil)
        #expect(SelectedContext.matches(saved, current: source(saved.text), permitted: true))
        #expect(!SelectedContext.matches(saved, current: source("  Cafe\u{301}  "), permitted: true))
        #expect(!SelectedContext.matches(saved, current: source(saved.text), permitted: false))
        #expect(!SelectedContext.matches(saved, current: nil, permitted: true))
    }

    @Test func checkboxChangesInvalidateAnOtherwiseIdenticalNote() throws {
        let id = UUID()
        func source(checked: Bool) -> SelectedSource? {
            let doc = NoteDocument(blocks: [.check(runs: [TextRun("Reviewed")], done: checked, indent: 0)])
            return SelectedContext.note(doc, noteID: note, title: "Tasks", line: 1, id: id)
        }
        let saved = try #require(source(checked: false))
        #expect(saved.locator.contains("unchecked"))
        #expect(!SelectedContext.matches(saved, current: source(checked: true), permitted: true))
    }

    @Test func transcriptNeedsAFinalSegmentWithItsOwnStableIdentityAndStart() throws {
        let id = UUID()
        func source(_ value: TranscriptSegment) -> SelectedSource? {
            SelectedContext.transcript(value, noteID: note, title: "Cedar", id: id)
        }
        var value = segment
        let saved = try #require(source(value))
        #expect(saved.kind == .transcript)
        #expect(saved.locator == "12:34")
        #expect(saved.text == value.text)
        value.start += 0.125
        #expect(!SelectedContext.matches(saved, current: source(value), permitted: true))
        value.start -= 0.125
        value.id = UUID()
        #expect(!SelectedContext.matches(saved, current: source(value), permitted: true))
        value.isFinal = false
        #expect(source(value) == nil)
        value.isFinal = true
        value.start = .nan
        #expect(source(value) == nil)
    }

    @Test func mailRequiresTheSelectedCopyAndIdentifiesShortenedContent() throws {
        let id = UUID()
        let body = MailBody(text: "The new price is $150.")
        let saved = try #require(SelectedContext.mail(message, body: body, bodyReady: true, id: id))
        #expect(saved.kind == .mail)
        #expect(!saved.isPartial)
        #expect(saved.text == body.text)
        var other = message
        other.mailbox = MailboxRef(url: "imap://account-b/INBOX")
        let copy = SelectedContext.mail(other, body: body, bodyReady: true, id: id)
        #expect(!SelectedContext.matches(saved, current: copy, permitted: true))
        var edited = message
        edited.recipients = [MailParticipant(name: "New contact", address: "new@fiction.invalid")]
        let changed = SelectedContext.mail(edited, body: body, bodyReady: true, id: id)
        #expect(!SelectedContext.matches(saved, current: changed, permitted: true))
        var rerouted = body
        rerouted.headers = ["reply-to": "new@fiction.invalid"]
        let newReply = SelectedContext.mail(message, body: rerouted, bodyReady: true, id: id)
        #expect(!SelectedContext.matches(saved, current: newReply, permitted: true))
        let preview = try #require(SelectedContext.mail(message, body: body, bodyReady: false, id: id))
        #expect(preview.isPartial)
        #expect(preview.text == message.snippet)
        let long = MailBody(text: MailMessageParser.cap(String(repeating: "a", count: 100_001)))
        #expect(SelectedContext.mail(message, body: long, bodyReady: true, id: id)?.isPartial == true)
        let html = MailBody(text: "Visible text only", headers: ["content-type": "text/html"])
        #expect(SelectedContext.mail(message, body: html, bodyReady: true, id: id)?.isPartial == true)
    }

    @Test func selectedMailRereadsOnlyTheAlreadyOpenedCompleteFile() async throws {
        let fixture = try MailStoreFixture.make()
        defer { fixture.remove() }
        let source = AppleMailSource(mailRoot: fixture.root)
        let inbox = try await source.messages(in: [.inbox], limit: 10)
        let message = try #require(inbox.first)
        let different = try #require(inbox.last)
        #expect(await source.selectedBody(of: message) == nil)
        let opened = try await source.body(of: message)
        #expect(await source.selectedBody(of: message) == opened)
        #expect(await source.selectedBody(of: different) == nil)
        let original = await source.emlxURL(for: message)
        let url = try #require(original)
        let data = try Data(contentsOf: url)
        let partial = url.deletingPathExtension().appendingPathExtension("partial.emlx")
        try FileManager.default.moveItem(at: url, to: partial)
        #expect(await source.selectedBody(of: message) == nil)
        _ = try await source.body(of: message)
        #expect(await source.selectedBody(of: message) == nil)
        try data.write(to: url)
        _ = try await source.body(of: message)
        try Data("9999\nSubject: Changed\n\nIncomplete".utf8).write(to: url)
        #expect(await source.selectedBody(of: message) == nil)
        _ = try await source.body(of: message)
        #expect(await source.selectedBody(of: message) == nil)
    }

    @Test func calendarDistinguishesRescheduledAndRepeatedOccurrences() throws {
        let id = UUID()
        var event = CalendarEvent(id: "weekly", occurrenceDate: date, title: "Cedar",
                                  start: date, end: date.addingTimeInterval(3600))
        let saved = try #require(SelectedContext.event(event, id: id))
        #expect(saved.kind == .event)
        #expect(saved.text.contains("Cedar"))
        event.occurrenceDate = date.addingTimeInterval(0.25)
        #expect(!SelectedContext.matches(saved, current: SelectedContext.event(event, id: id), permitted: true))
        event.occurrenceDate = date
        event.location = "Free"
        let place = try #require(SelectedContext.event(event, id: id))
        event.location = nil
        event.isFree = true
        #expect(!SelectedContext.matches(place, current: SelectedContext.event(event, id: id), permitted: true))
        event.isFree = false
        event.end.addTimeInterval(60)
        #expect(!SelectedContext.matches(saved, current: SelectedContext.event(event, id: id), permitted: true))
        event.end = .distantPast
        #expect(SelectedContext.event(event, id: id) == nil)
    }

    @Test func fileIdentityIncludesTheChosenPathAndItsCurrentContents() async throws {
        let folder = try FindTempFolder()
        let csv = "Plan,Amount,Date\nCEDAR-1,$150,"
        let url = try folder.write("one/prices.csv", csv)
        let other = try folder.write("two/prices.csv", csv)
        let id = UUID()
        let saved = try await SelectedContext.file(url, id: id)
        #expect(saved.kind == .file)
        #expect(saved.title == "prices.csv")
        #expect(saved.text == csv)
        #expect(!saved.isPartial)
        let again = try await SelectedContext.file(url, id: id)
        #expect(SelectedContext.matches(saved, current: again, permitted: true))
        let copy = try await SelectedContext.file(other, id: id)
        #expect(!SelectedContext.matches(saved, current: copy, permitted: true))
        try folder.write("one/prices.csv", csv + "2027-03-01")
        let changed = try await SelectedContext.file(url, id: id)
        #expect(!SelectedContext.matches(saved, current: changed, permitted: true))
    }

    @MainActor @Test func laterCheckCannotAuthorizeAReplacedSelectedFile() async throws {
        let folder = try FindTempFolder()
        defer { withExtendedLifetime(folder) {} }
        let url = try folder.write("prices.csv", "Plan,Amount\nCedar,120")
        let id = UUID()
        let file = try await SelectedContext.fileInput(url, id: id)
        let original = try await SelectedContext.file(url, id: id)
        #expect(file.source == original)
        #expect(file.isCurrent())
        #expect(await file.validate())
        let other = try #require(SelectedTextAdapter.source("Later selection", id: UUID()))
        let later = SelectedInput(source: other) {
            await Task.yield()
            do {
                // Even an identical copy has a different file identity.
                try Data(original.text.utf8).write(to: url, options: .atomic)
            } catch {
                Issue.record("Failed to replace the synthetic file.")
            }
            return true
        }
        let invalid = await SelectedInput.invalidIDs(in: [file, later], sessionIsCurrent: { true })
        #expect(invalid == Set([id]))
        #expect(!file.isCurrent())
    }

    @MainActor @Test func finalFileCheckRejectsEditsAndRemoval() async throws {
        let folder = try FindTempFolder()
        defer { withExtendedLifetime(folder) {} }
        let url = try folder.write("selection.txt", "First")
        let original = try await SelectedContext.fileInput(url, id: UUID())
        try folder.write("selection.txt", "New contents")
        #expect(!original.isCurrent())
        let updated = try await SelectedContext.fileInput(url, id: UUID())
        #expect(updated.isCurrent())
        try FileManager.default.removeItem(at: url)
        #expect(!updated.isCurrent())
    }

    @Test func truncatedFileIsMarkedAndRemoteURLIsRejected() async throws {
        let folder = try FindTempFolder()
        let text = String(repeating: "a", count: ChatAttachmentReader.storedCharacterLimit + 1)
        let url = try folder.write("long.txt", text)
        let selected = try await SelectedContext.file(url, id: UUID())
        #expect(selected.isPartial)
        #expect(selected.text.count == ChatAttachmentReader.storedCharacterLimit)
        let broken = try folder.write("partial.tsv", "Item\tAmount\nCedar\t12")
        var data = try Data(contentsOf: broken)
        data.append(0xC3) // An incomplete UTF-8 scalar dropped by Find's reader.
        try data.write(to: broken)
        let damaged = try await SelectedContext.file(broken, id: UUID())
        #expect(damaged.isPartial)
        for urlString in ["https://fiction.invalid/sheet.csv", "file://fiction.invalid/sheet.csv"] {
            let remote = try #require(URL(string: urlString))
            await #expect(throws: ChatAttachmentError.self) {
                _ = try await SelectedContext.file(remote, id: UUID())
            }
        }
    }
}
