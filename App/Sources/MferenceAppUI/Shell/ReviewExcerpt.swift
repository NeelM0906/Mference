import Foundation
import MferenceAppCore
import SwiftData

/// A selectable passage, not a note-wide search preview. Two lines in
/// the same note can be chosen and cited independently.
struct ReviewExcerpt: Identifiable {
    let hit: NoteSearchHit
    let line: Int?
    let isChecked: Bool?

    var id: String { line.map { "\(hit.noteID)-line-\($0)" } ?? hit.id }

    // displayTitle(of:) can fall back to an entirely different body line.
    static func title(of note: Note) -> String {
        note.title.isEmpty ? "Untitled note" : note.title
    }

    var label: String {
        if let line {
            let location = "\(hit.title) · line \(line)"
            guard let isChecked else { return location }
            return location + (isChecked ? " · checked" : " · unchecked")
        }
        if case .transcript(_, let time) = hit.match {
            return hit.title + " · " + VoiceFormat.clock(time)
        }
        return hit.title
    }

    var reviewLocation: NoteReviewIndex.Location? {
        let position: NoteReviewIndex.Position
        if let line {
            position = .line(line)
        } else if case .transcript(let id, let start) = hit.match {
            position = .transcript(id, start)
        } else {
            return nil
        }
        return NoteReviewIndex.Location(note: hit.noteID, kind: hit.kind.rawValue, position: position)
    }

    var reviewSelection: NoteReviewIndex.Selection? {
        guard let location = reviewLocation else { return nil }
        return .init(location: location, text: label + "\n" + hit.snippet)
    }

    static func current(_ location: NoteReviewIndex.Location, in store: NoteStore) -> ReviewExcerpt? {
        guard let note = try? store.note(id: location.note), !note.isDeleted, note.modelContext != nil,
              note.deletedAt == nil, !store.isBeingDeleted(note), note.kind.rawValue == location.kind else { return nil }
        let document = store.document(of: note)
        guard document.readOnlyReason == nil else { return nil }
        let title = Self.title(of: note)
        switch location.position {
        case .line(let line):
            guard line > 0,
                  let value = document.reviewLines.enumerated()
                    .first(where: { $0.offset + 1 == line })?.element else { return nil }
            let hit = NoteSearchHit(noteID: note.id, title: title, kind: note.kind, match: .body,
                                    snippet: String(value.text))
            return ReviewExcerpt(hit: hit, line: line, isChecked: value.isChecked)
        case .transcript(let id, let time):
            let matches = NoteSearch.transcript(note.recording?.transcriptJSON).filter { $0.id == id }
            guard matches.count == 1, let segment = matches.first, segment.isFinal, segment.start == time,
                  time.isFinite, time >= 0, time < Double(Int.max) else { return nil }
            let hit = NoteSearchHit(noteID: note.id, title: title, kind: note.kind,
                                    match: .transcript(segmentID: id, time: time), snippet: segment.text)
            return ReviewExcerpt(hit: hit, line: nil, isChecked: nil)
        }
    }

    /// Re-read just the selected note. Transcript edits need not advance updatedAt.
    func isCurrent(in store: NoteStore) -> Bool {
        guard let note = try? store.note(id: hit.noteID), note.deletedAt == nil,
              !store.isBeingDeleted(note), note.kind == hit.kind,
              Self.title(of: note).utf8.elementsEqual(hit.title.utf8) else { return false }
        if let line {
            let lines = store.document(of: note).reviewLines
            guard let current = lines.enumerated().first(where: { $0.offset + 1 == line })?.element else { return false }
            return current.isChecked == isChecked && current.text.utf8.elementsEqual(hit.snippet.utf8)
        }
        guard case .transcript(let id, let time) = hit.match else { return false }
        return NoteSearch.transcript(note.recording?.transcriptJSON).contains {
            $0.isFinal && $0.id == id && $0.start == time && $0.text.utf8.elementsEqual(hit.snippet.utf8)
        }
    }
}

private extension NoteDocument {
    /// Keep the text-only line numbers from plainText. A checkbox adds
    /// evidence to the label without altering a literal quote or its search.
    var reviewLines: some Sequence<(text: Substring, isChecked: Bool?)> {
        blocks.lazy.flatMap { block -> [(text: Substring, isChecked: Bool?)] in
            let text = block.text
            guard block.isText || !text.isEmpty else { return [] }
            let checked: Bool? = if case .check(_, let done, _) = block { done } else { nil }
            return text.split(omittingEmptySubsequences: false, whereSeparator: \.isNewline)
                .map { (text: $0, isChecked: checked) }
        }
    }
}

extension NoteStore {
    /// Use the existing folded index to narrow candidates. Only a single
    /// line or final segment can support a quote. Keep ⌘K's broader semantics.
    func reviewExcerpts(_ query: String, limit: Int = 8) async throws -> [ReviewExcerpt] {
        try Task.checkCancellation()
        let input = query.trimmingCharacters(in: .whitespacesAndNewlines)
        let quoted = input.count >= 2 && ((input.first == "\"" && input.last == "\"")
                                         || (input.first == "“" && input.last == "”"))
        let phrase = quoted ? String(input.dropFirst().dropLast()) : input
        let terms = NoteSearch.terms(phrase)
        guard !terms.isEmpty, limit > 0 else { return [] }
        func matches(_ text: String) -> Bool {
            quoted ? text.range(of: phrase, options: .literal) != nil
                   : NoteSearch.matches(unfolded: text, terms: terms)
        }

        let start = revision
        @MainActor func checkSearch() async throws {
            await Task.yield()
            try Task.checkCancellation()
            guard start == self.revision else { throw CancellationError() }
        }
        var hits: [ReviewExcerpt] = []
        for note in try notes(in: .all, matching: phrase) {
            try await checkSearch()
            let title = ReviewExcerpt.title(of: note)
            for (index, line) in document(of: note).reviewLines.enumerated() {
                if index > 0, index.isMultiple(of: 128) { try await checkSearch() }
                let text = String(line.text)
                guard matches(text) else { continue }
                let hit = NoteSearchHit(noteID: note.id, title: title, kind: note.kind, match: .body, snippet: text)
                hits.append(ReviewExcerpt(hit: hit, line: index + 1, isChecked: line.isChecked))
                if hits.count == limit { return hits }
            }
            for (index, segment) in NoteSearch.transcript(note.recording?.transcriptJSON).enumerated() {
                if index > 0, index.isMultiple(of: 128) { try await checkSearch() }
                guard segment.isFinal, matches(segment.text) else { continue }
                let hit = NoteSearchHit(noteID: note.id, title: title, kind: note.kind,
                                        match: .transcript(segmentID: segment.id, time: segment.start),
                                        snippet: segment.text)
                hits.append(ReviewExcerpt(hit: hit, line: nil, isChecked: nil))
                if hits.count == limit { return hits }
            }
        }
        return hits
    }
}
