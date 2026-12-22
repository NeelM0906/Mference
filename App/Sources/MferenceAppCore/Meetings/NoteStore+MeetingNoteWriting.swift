import Foundation

/// Meeting and file notes write through the Notes store, so the summary,
/// action items and meeting lines are ordinary note content: saved with the
/// body, searchable, editable, and still there after a relaunch (spec 4.5).
extension NoteStore: MeetingNoteWriting {
    public func createNote(id: UUID, kind: NoteKind, title: String, createdAt: Date) throws {
        // The id was chosen before: it names the recordings folder.
        try createNote(id: id, kind: kind, title: title, now: createdAt)
    }

    public func setTitle(_ title: String, of noteID: UUID) throws {
        guard let note = try self.note(id: noteID) else { return }
        try setTitle(title, of: note)
    }

    public func replaceMeetingSections(_ sections: MeetingSections, in noteID: UUID) throws {
        try edit(noteID) { $0 = MeetingBlocks.replacingSections(in: $0, with: sections) }
    }

    public func renameSpeaker(from oldName: String, to newName: String, in noteID: UUID) throws {
        guard let note = try self.note(id: noteID) else { return }
        let document = document(of: note)
        let renamed = MeetingBlocks.renamingSpeaker(in: document.blocks, from: oldName, to: newName)
        guard renamed != document.blocks else { return }
        try edit(noteID) { $0 = MeetingBlocks.renamingSpeaker(in: $0, from: oldName, to: newName) }
    }

    public func canWrite(_ noteID: UUID) -> Bool {
        guard let note = try? self.note(id: noteID) else { return false }
        return document(of: note).readOnlyReason == nil
    }

    public func actionItems(in noteID: UUID) -> [MeetingActionItemRow] {
        guard let note = try? self.note(id: noteID) else { return [] }
        return MeetingBlocks.actionItems(in: document(of: note).blocks)
    }

    public func summaryText(in noteID: UUID) -> String? {
        guard let note = try? self.note(id: noteID) else { return nil }
        return MeetingBlocks.summaryText(in: document(of: note).blocks)
    }

    public func personalNotes(in noteID: UUID) -> String {
        guard let note = try? self.note(id: noteID) else { return "" }
        return MeetingBlocks.personalNotes(in: document(of: note).blocks)
    }

    public func appendParagraph(_ text: String, to noteID: UUID) throws {
        try edit(noteID) { $0.append(.paragraph(runs: [TextRun(text)])) }
    }

    public func appendMarker(at time: TimeInterval, to noteID: UUID) throws {
        try edit(noteID) { $0.append(.marker(time: time)) }
    }

    /// Deleting for good applies only to notes in Recently deleted, so the
    /// note goes there first. If its files can't be removed it stays there,
    /// and the next purge retries.
    public func discardNote(_ noteID: UUID) async {
        guard let note = try? self.note(id: noteID) else { return }
        if note.deletedAt == nil { try? moveToTrash(note) }
        try? await deletePermanently(note)
    }

    /// Edits only the text of a final segment. A stale editor must never
    /// replace a newer transcript, re-time speech or rewrite the note body.
    public func correct(_ original: TranscriptSegment, text: String, in noteID: UUID,
                        transcript: TranscriptModel) throws {
        let replacement = text.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !replacement.isEmpty, original.isFinal,
              let note = try note(id: noteID), note.deletedAt == nil, canWrite(noteID),
              let recording = note.recording, recording.transcriptionState == .done,
              let index = recording.segments.firstIndex(of: original),
              transcript.segments.contains(original) else { throw NoteStoreError.gone }
        var segments = recording.segments
        segments[index].text = replacement
        guard let encoded = RecordingCoding.encode(segments) else { throw CocoaError(.fileWriteUnknown) }
        let prior = recording.transcriptJSON
        let oldSearch = note.searchText
        recording.transcriptJSON = encoded
        do {
            try transcriptDidChange(in: note)
        } catch {
            recording.transcriptJSON = prior
            note.searchText = oldSearch
            throw error
        }
        transcript.upsert(segments[index])
    }

    public func transcriptDidChange(in noteID: UUID) {
        guard let note = try? self.note(id: noteID) else { return }
        try? transcriptDidChange(in: note)
    }

    /// Reads the body, changes its blocks, saves (refused for a body this
    /// build must not overwrite).
    private func edit(_ noteID: UUID, _ change: (inout [NoteDocument.Block]) -> Void) throws {
        guard let note = try self.note(id: noteID) else { return }
        var document = document(of: note)
        change(&document.blocks)
        try save(document, to: note)
    }
}

/// How the summary sections look as note blocks, right after the title
/// line, per recording kind:
/// - meeting: "What happened" + a paragraph, "Decisions" + bullets (when
///   there are some), "Action items" + checklist rows ("text · owner · due …");
/// - talk and lecture: "Overview" + a paragraph, "Key ideas" + bullets,
///   "Takeaway" + a paragraph, "Quotes" + each quote and its time chip;
/// - memo: "Summary" + bullets, "To-dos" + checklist rows.
///
/// The first generated heading ends with an invisible word joiner
/// (U+2060), and a line holding only that mark ends the sections: together
/// they mark the range as written by the summary, so only that range is ever
/// replaced or left out of the person's notes (the person's own bullets or
/// checklist right after it stay theirs). A heading the person typed has no
/// mark and is never touched; if the person retypes the generated heading,
/// the mark goes and the next summary is inserted fresh.
enum MeetingBlocks {
    static let generatedMark = "\u{2060}"
    static let summaryHeading = "Summary"
    static let whatHappenedHeading = "What happened"
    static let overviewHeading = "Overview"
    static let keyIdeasHeading = "Key ideas"
    static let takeawayHeading = "Takeaway"
    static let quotesHeading = "Quotes"
    static let decisionsHeading = "Decisions"
    static let actionItemsHeading = "Action items"
    static let todosHeading = "To-dos"
    static let ownerSeparator = " · "
    static let duePrefix = "due "

    /// The headings a generated range can start with.
    static let firstHeadings: Set<String> = [summaryHeading, whatHappenedHeading, overviewHeading]

    /// What may follow each generated heading while the end line is missing.
    private enum Content { case bullets, paragraph, quotes, checks }
    private static let contents: [String: Content] = [
        summaryHeading: .bullets, whatHappenedHeading: .paragraph, overviewHeading: .paragraph,
        keyIdeasHeading: .bullets, takeawayHeading: .paragraph, quotesHeading: .quotes,
        decisionsHeading: .bullets, actionItemsHeading: .checks, todosHeading: .checks,
    ]

    static func blocks(for sections: MeetingSections) -> [NoteDocument.Block] {
        var parts: [(heading: String, blocks: [NoteDocument.Block])] = []
        func bullets(_ items: [String]) -> [NoteDocument.Block] { items.map { .bullet(runs: [TextRun($0)], indent: 0) } }
        func paragraph(_ text: String?) -> [NoteDocument.Block] {
            text.map { [.paragraph(runs: [TextRun($0)])] } ?? []
        }
        func checks(_ items: [MeetingActionItem]) -> [NoteDocument.Block] {
            items.map { .check(runs: [TextRun(rowText($0))], done: false, indent: 0) }
        }
        switch sections.kind {
        case .meeting:
            if sections.overview != nil || sections.summary.isEmpty {
                parts.append((whatHappenedHeading, paragraph(sections.overview)))
            }
            parts.append((summaryHeading, bullets(sections.summary)))
            parts.append((decisionsHeading, bullets(sections.decisions)))
            parts.append((actionItemsHeading, checks(sections.actionItems)))
        case .talk, .lecture:
            parts.append((overviewHeading, paragraph(sections.overview)))
            parts.append((keyIdeasHeading, bullets(sections.keyIdeas)))
            parts.append((takeawayHeading, paragraph(sections.takeaway)))
            parts.append((quotesHeading, sections.quotes.flatMap { quote -> [NoteDocument.Block] in
                var lines: [NoteDocument.Block] = [.paragraph(runs: [TextRun("\u{201C}\(quote.text)\u{201D}")])]
                if let id = quote.segmentID { lines.append(.transcriptAnchor(segmentID: id)) }
                return lines
            }))
        case .memo:
            parts.append((summaryHeading, bullets(sections.summary)))
            parts.append((todosHeading, checks(sections.actionItems)))
        }
        parts = parts.filter { !$0.blocks.isEmpty }
        if parts.isEmpty { parts = [(sections.kind == .meeting ? whatHappenedHeading : summaryHeading, [])] }
        var blocks: [NoteDocument.Block] = []
        for (index, part) in parts.enumerated() {
            blocks.append(.heading(level: .heading, runs: [TextRun(part.heading + (index == 0 ? generatedMark : ""))]))
            blocks += part.blocks
        }
        blocks.append(endMarker)
        return blocks
    }

    /// "Recruit ten beta users · Priya · due Friday".
    static func rowText(_ item: MeetingActionItem) -> String {
        var text = item.text
        if let owner = item.owner { text += ownerSeparator + owner }
        if let due = item.separateDue { text += ownerSeparator + duePrefix + due }
        return text
    }

    /// The line that ends the generated sections: just the mark, shown as
    /// an empty line.
    static let endMarker = NoteDocument.Block.paragraph(runs: [TextRun(generatedMark)])

    private static func isEndMarker(_ block: NoteDocument.Block) -> Bool {
        guard case .paragraph(let runs) = block else { return false }
        return runs.map(\.text).joined() == generatedMark
    }

    private static func isGeneratedStart(_ block: NoteDocument.Block) -> Bool {
        guard let text = headingText(block), text.hasSuffix(generatedMark) else { return false }
        return firstHeadings.contains(String(text.dropLast()).trimmingCharacters(in: .whitespaces))
    }

    /// The generated sections' blocks: the marked first heading and
    /// everything after it that still has the sections' shape. They are
    /// written right after the title line, but lines the person typed while
    /// the summary was written are merged in above them, so the heading is
    /// looked for wherever it is.
    static func sectionRange(in blocks: [NoteDocument.Block]) -> Range<Int>? {
        guard let start = blocks.firstIndex(where: isGeneratedStart) else { return nil }
        if let end = blocks[(start + 1)...].firstIndex(where: isEndMarker) { return start..<(end + 1) }
        // No end line (the person typed into it or deleted it): the blocks
        // that still have the sections' shape, each heading once.
        let first = headingText(blocks[start]).map { String($0.dropLast()) } ?? summaryHeading
        var seen: Set<String> = [first]
        var content = contents[first] ?? .bullets
        var paragraphs = 0
        var index = start + 1
        while index < blocks.count {
            let block = blocks[index]
            if let heading = headingText(block).map({ $0.trimmingCharacters(in: .whitespaces) }),
               let next = contents[heading], !seen.contains(heading) {
                seen.insert(heading)
                content = next
                paragraphs = 0
            } else {
                switch (content, block) {
                case (.bullets, .bullet), (.checks, .check), (.quotes, .transcriptAnchor): break
                case (.quotes, .paragraph(let runs)) where runs.map(\.text).joined().hasPrefix("\u{201C}"): break
                case (.paragraph, .paragraph) where paragraphs == 0: paragraphs += 1
                default: return start..<index
                }
            }
            index += 1
        }
        return start..<index
    }

    /// Replaces the sections written before (Redo), or puts them after the title line.
    static func replacingSections(in blocks: [NoteDocument.Block], with sections: MeetingSections)
        -> [NoteDocument.Block] {
        var result = blocks
        let fresh = Self.blocks(for: sections)
        if let range = sectionRange(in: blocks) {
            result.replaceSubrange(range, with: fresh)
        } else {
            result.insert(contentsOf: fresh, at: firstBodyIndex(blocks))
        }
        return result
    }

    /// The written summary, one line per block (its kind, indent, tick,
    /// formatting and text, each length-prefixed), built by hand so the same
    /// summary gives the same text in every launch and build; nil without a
    /// summary. The end line and the invisible mark are left out: typing on
    /// that line, or joining it to the last row, changes nothing a rewrite
    /// would replace.
    static func summaryText(in blocks: [NoteDocument.Block]) -> String? {
        guard let range = sectionRange(in: blocks) else { return nil }
        return blocks[range].filter { !isEndMarker($0) }.map(canonicalLine).joined(separator: "\n")
    }

    private static func canonicalLine(_ block: NoteDocument.Block) -> String {
        func field(_ text: String) -> String { "\(text.utf8.count):\(text)" }
        func runs(_ runs: [TextRun]) -> String {
            // Without the mark, empty runs dropped and like runs joined, as an edit may split them.
            var merged: [TextRun] = []
            for var run in runs {
                run.text = run.text.replacingOccurrences(of: generatedMark, with: "")
                guard !run.text.isEmpty else { continue }
                if let last = merged.last, last.bold == run.bold, last.italic == run.italic,
                   last.underline == run.underline, last.strikethrough == run.strikethrough, last.link == run.link {
                    merged[merged.count - 1].text += run.text
                } else {
                    merged.append(run)
                }
            }
            return merged.map { run in
                let flags = (run.bold ? "b" : "") + (run.italic ? "i" : "") + (run.underline ? "u" : "")
                    + (run.strikethrough ? "s" : "")
                return "[\(flags) \(field(run.link?.absoluteString ?? "")) \(field(run.text))]"
            }.joined()
        }
        switch block {
        case .heading(let level, let text): return "heading \(level.rawValue) " + runs(text)
        case .paragraph(let text): return "paragraph " + runs(text)
        case .bullet(let text, let indent): return "bullet \(indent) " + runs(text)
        case .numbered(let text, let indent): return "numbered \(indent) " + runs(text)
        case .check(let text, let done, let indent): return "check \(indent) \(done ? "done" : "open") " + runs(text)
        case .image(let id): return "image " + field(id)
        case .audio(let id): return "audio " + field(id)
        case .transcriptAnchor(let segment): return "anchor " + segment.uuidString
        case .marker(let time): return "marker \(time)"
        case .unknown: return "unknown " + field(block.text)
        }
    }

    /// The checklist rows under "Action items" or "To-dos" as they stand now.
    static func actionItems(in blocks: [NoteDocument.Block]) -> [MeetingActionItemRow] {
        guard let range = sectionRange(in: blocks) else { return [] }
        var inActionItems = false
        var rows: [MeetingActionItemRow] = []
        for block in blocks[range] {
            if let heading = headingText(block) {
                let name = heading.trimmingCharacters(in: CharacterSet.whitespaces.union(CharacterSet(charactersIn: generatedMark)))
                inActionItems = name == actionItemsHeading || name == todosHeading
                continue
            }
            guard inActionItems, case .check(let runs, let done, _) = block else { continue }
            // Backspace can join the generated end marker to this row.
            let trim = CharacterSet.whitespacesAndNewlines.union(CharacterSet(charactersIn: generatedMark))
            let text = runs.map(\.text).joined().trimmingCharacters(in: trim)
            guard let item = parseRow(text) else { continue }
            rows.append(MeetingActionItemRow(item: item, isDone: done))
        }
        return rows
    }

    /// "text · owner · due when" back into its parts.
    static func parseRow(_ text: String) -> MeetingActionItem? {
        guard !text.isEmpty else { return nil }
        var parts = text.components(separatedBy: ownerSeparator).map { $0.trimmingCharacters(in: .whitespaces) }
        var due: String?
        if parts.count > 1, let last = parts.last, last.hasPrefix(duePrefix), last.count > duePrefix.count {
            due = String(last.dropFirst(duePrefix.count))
            parts.removeLast()
        }
        var owner: String?
        if parts.count > 1, let last = parts.last, !last.isEmpty {
            owner = last
            parts.removeLast()
        }
        let task = parts.joined(separator: ownerSeparator).trimmingCharacters(in: .whitespaces)
        guard !task.isEmpty else { return MeetingActionItem(text: text) }
        return MeetingActionItem(text: task, owner: owner, due: due)
    }

    // MARK: Renaming a speaker

    /// The sections' text with `oldName` (a whole name, not part of a word)
    /// changed to `newName`.
    static func renaming(_ sections: MeetingSections, from oldName: String, to newName: String) -> MeetingSections {
        renaming(sections, by: [oldName: newName])
    }

    /// Match the original strings once so a replacement that is itself
    /// another speaker's old name cannot be renamed a second time.
    static func renaming(_ sections: MeetingSections, by names: [String: String]) -> MeetingSections {
        guard names.contains(where: { $0.key != $0.value }) else { return sections }
        let alternatives = names.keys.filter { !$0.isEmpty }.sorted { $0.count > $1.count }
            .map { NSRegularExpression.escapedPattern(for: $0) }.joined(separator: "|")
        guard !alternatives.isEmpty, let pattern = try? NSRegularExpression(
            pattern: "(?<![\\p{L}\\p{N}])(?:" + alternatives + ")(?![\\p{L}\\p{N}])")
        else { return sections }
        func swap(_ text: String) -> String {
            let matches = pattern.matches(in: text, range: NSRange(text.startIndex..., in: text))
            guard !matches.isEmpty else { return text }
            let result = NSMutableString(string: text)
            for match in matches.reversed() {
                if let name = names[(text as NSString).substring(with: match.range)] {
                    result.replaceCharacters(in: match.range, with: name)
                }
            }
            return result as String
        }
        var result = sections
        result.overview = sections.overview.map(swap)
        result.summary = sections.summary.map(swap)
        result.keyIdeas = sections.keyIdeas.map(swap)
        result.takeaway = sections.takeaway.map(swap)
        result.decisions = sections.decisions.map(swap)
        result.actionItems = sections.actionItems.map {
            MeetingActionItem(text: swap($0.text), owner: $0.owner.map(swap), due: $0.due)
        }
        return result
    }

    /// The generated range's runs with the name changed; the person's own
    /// lines and the quotes (the speaker's words) stay as they are.
    static func renamingSpeaker(in blocks: [NoteDocument.Block], from oldName: String,
                                to newName: String) -> [NoteDocument.Block] {
        guard let range = sectionRange(in: blocks) else { return blocks }
        var result = blocks
        var inQuotes = false
        for index in range {
            if let heading = headingText(blocks[index]) {
                inQuotes = heading.trimmingCharacters(in: .whitespaces) == quotesHeading
                continue
            }
            guard !inQuotes else { continue }
            func swap(_ runs: [TextRun], checklist: Bool = false) -> [TextRun] {
                var remaining = Int.max
                if checklist {
                    // A separate deadline is never a speaker. A different
                    // owner's full name can also contain this speaker's name.
                    let text = runs.map(\.text).joined()
                    let trim = CharacterSet.whitespacesAndNewlines.union(CharacterSet(charactersIn: generatedMark))
                    if let item = parseRow(text.trimmingCharacters(in: trim)) {
                        var prefix = text[...]
                        if item.due != nil, let due = prefix.range(of: ownerSeparator, options: .backwards) {
                            prefix = prefix[..<due.lowerBound]
                        }
                        if let owner = item.owner, owner != oldName,
                           let field = prefix.range(of: ownerSeparator, options: .backwards) {
                            prefix = prefix[..<field.lowerBound]
                        }
                        remaining = prefix.utf16.count
                    }
                }
                // The boundary may fall inside a styled run.
                return runs.map { run in
                    guard remaining > 0 else { return run }
                    let text = run.text as NSString
                    let count = min(remaining, text.length)
                    remaining -= count
                    var run = run
                    run.text = replacingName(oldName, with: newName, in: text.substring(to: count))
                        + text.substring(from: count)
                    return run
                }
            }
            switch blocks[index] {
            case .paragraph(let runs): result[index] = .paragraph(runs: swap(runs))
            case .bullet(let runs, let indent): result[index] = .bullet(runs: swap(runs), indent: indent)
            case .check(let runs, let done, let indent): result[index] = .check(runs: swap(runs, checklist: true), done: done, indent: indent)
            default: break
            }
        }
        return result
    }

    static func replacingName(_ oldName: String, with newName: String, in text: String) -> String {
        let old = oldName.trimmingCharacters(in: .whitespaces)
        guard !old.isEmpty, old != newName, text.contains(old),
              let pattern = try? NSRegularExpression(
                pattern: "(?<![\\p{L}\\p{N}])" + NSRegularExpression.escapedPattern(for: old) + "(?![\\p{L}\\p{N}])")
        else { return text }
        return pattern.stringByReplacingMatches(in: text, range: NSRange(text.startIndex..., in: text),
                                                withTemplate: NSRegularExpression.escapedTemplate(for: newName))
    }

    /// What the person typed: the body's text outside the title line, the
    /// generated sections and the lines the meeting layer wrote.
    static func personalNotes(in blocks: [NoteDocument.Block]) -> String {
        let skipped = sectionRange(in: blocks)
        let start = firstBodyIndex(blocks)
        return blocks.indices.filter { $0 >= start && !(skipped?.contains($0) ?? false) }
            .map { blocks[$0] }
            .filter(\.isText)
            .map { $0.text.trimmingCharacters(in: CharacterSet.whitespaces.union(CharacterSet(charactersIn: generatedMark))) }
            .filter { !$0.isEmpty && !MeetingCopy.isMeetingLine($0) }
            .joined(separator: "\n")
    }

    private static func headingText(_ block: NoteDocument.Block) -> String? {
        guard case .heading(.heading, let runs) = block else { return nil }
        return runs.map(\.text).joined()
    }

    private static func firstBodyIndex(_ blocks: [NoteDocument.Block]) -> Int {
        if case .heading(.title, _)? = blocks.first { return 1 }
        return 0
    }
}
