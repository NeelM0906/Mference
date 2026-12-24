#if DEBUG
import Foundation
import MferenceAppCore
@testable import MferenceAppUI
import SwiftData
import Testing

/// All three live selections carry the
/// same bytes. Only the note is revoked, and only the paste is removed.
@MainActor @Suite struct SelectedSourceIdentityTests {
    @Test func removingPasteDuringFileCheckCannotKeepAnAlreadyRevokedNote() async throws {
        let root = URL.temporaryDirectory.appending(path: UUID().uuidString, directoryHint: .isDirectory)
        try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: root) }
        let file = root.appending(path: "Pickup.txt")
        let text = "Mallowgate opens Friday."
        try Data(text.utf8).write(to: file)
        let store = SelectedDraftStore(url: root.appending(path: "review.json"))
        let engine = ScriptedEngineService(fallback: .init(content: "Friday [1]."))
        let services = AppServices.preview()
        let notes = services.notes
        let first = try notes.createNote(title: "Pickup", body: [.paragraph(runs: [TextRun(text)])])
        let twin = try notes.createNote(title: "Pickup", body: [.paragraph(runs: [TextRun(text)])])
        let hits = try await notes.reviewExcerpts("Mallowgate")
        let original = try #require(hits.first { $0.hit.noteID == first.id })
        let replacement = try #require(hits.first { $0.hit.noteID == twin.id })

        let initial = SelectedReview(engine: engine, model: .gemma4_12b, store: store)
        initial.add(try #require(SelectedContextPicker.noteInput(original, in: notes)))
        await initial.addFiles([file])
        initial.addText(text)
        let copies = initial.sources
        try #require(copies.map(\.kind) == [.note, .file, .text])
        try #require(copies.allSatisfy { $0.text == text })
        initial.question = "Which day?"
        await initial.ask()
        initial.editAnswer()
        initial.save()
        try #require(initial.isSaved)
        initial.close()

        let live = SelectedReview(engine: engine, model: .gemma4_12b, store: store)
        defer { live.close() }
        live.reopen()
        try #require(live.sources.isEmpty && live.archivedSources == copies)
        live.startFollowUp()
        live.question += "Confirm the day."
        let wrongNote = try #require(SelectedContextPicker.noteInput(replacement, in: notes))
        live.add(wrongNote)
        await live.addFiles([file])
        live.addText(text)
        try #require(live.needsOriginals && !live.matchesOriginal(at: 0))
        try #require(live.matchesOriginal(at: 1) && live.matchesOriginal(at: 2))
        await live.ask()
        #expect(engine.requests.count == 1)
        for source in live.sources { live.remove(source.id) }

        let note = try #require(SelectedContextPicker.noteInput(original, in: notes))
        let selectedFile = try await SelectedContext.fileInput(file, id: UUID())
        live.add(note)
        // Schedule the user's removal at the second validator, after the
        // first validation has already reported the note as unavailable.
        live.add(SelectedInput(source: selectedFile.source, isCurrent: selectedFile.isCurrent) { [weak live] in
            if note.isCurrent() { return await selectedFile.validate() }
            await Task.yield()
            guard let live, let paste = live.sources.first(where: { $0.kind == .text }) else {
                Issue.record("Missing pasted selection during file validation.")
                return false
            }
            live.remove(paste.id)
            return await selectedFile.validate()
        })
        live.addText(text)
        try #require(live.canAsk)
        try #require(Set(live.sources.map(\.id)).isDisjoint(with: copies.map(\.id)))
        try notes.moveToTrash(first)
        try #require(!note.isCurrent() && wrongNote.isCurrent())
        await live.resume()

        #expect(live.sources == [selectedFile.source])
        #expect(live.excerpts == [selectedFile.source])
        #expect(live.needsOriginals && !live.canAsk && live.answer.isEmpty)
        // Restoring the trashed note cannot replace explicit reselection.
        try notes.restore(first)
        live.addText(text)
        #expect(live.needsOriginals && !live.canAsk)
        await live.ask()
        #expect(try store.load()?.sources == copies)
        #expect(engine.requests.count == 1)
    }
}
#endif
