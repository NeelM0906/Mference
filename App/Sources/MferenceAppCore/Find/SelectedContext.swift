import Foundation

/// Read only the item a person chose. The caller holds the live reference
/// and permission check. The saved revision never contains raw paths or IDs.
public enum SelectedContext {
    public static func matches(_ saved: SelectedSource, current: SelectedSource?, permitted: Bool) -> Bool {
        permitted && saved == current
    }

    public static func note(_ document: NoteDocument, noteID: UUID, title: String,
                            line: Int, id: UUID) -> SelectedSource? {
        guard document.readOnlyReason == nil, line > 0 else { return nil }
        // Match ReviewExcerpt's text-only numbering including blank lines.
        var number = 0
        for block in document.blocks where block.isText || !block.text.isEmpty {
            for text in block.text.split(omittingEmptySubsequences: false, whereSeparator: \.isNewline) {
                number += 1
                guard number == line else { continue }
                var locator = "Line \(line)"
                if case .check(_, let done, _) = block { locator += done ? " · checked" : " · unchecked" }
                return snapshot(id, .note, [noteID.uuidString], title, locator, String(text))
            }
        }
        return nil
    }

    public static func transcript(_ segment: TranscriptSegment, noteID: UUID, title: String,
                                  id: UUID) -> SelectedSource? {
        guard segment.isFinal, segment.start >= 0, segment.start < Double(Int.max),
              segment.end.isFinite, segment.end >= segment.start else { return nil }
        let origin = [noteID.uuidString, segment.id.uuidString, String(segment.start.bitPattern),
                      String(segment.end.bitPattern), segment.track.rawValue, segment.speakerID]
        return snapshot(id, .transcript, origin, title, NoteExport.clock(segment.start), segment.text)
    }

    public static func mail(_ message: MailMessageSummary, body: MailBody?,
                            bodyReady: Bool, id: UUID) -> SelectedSource? {
        guard let body, message.date.timeIntervalSinceReferenceDate.isFinite else { return nil }
        let text = bodyReady ? body.text : message.snippet
        let title = message.subject.isEmpty ? "Untitled message" : message.subject
        let locator = "\(message.senderDisplay) · \(message.date.ISO8601Format())"
        // The parser can shorten HTML before it becomes plain text, and
        // chooses a single body from multipart messages.
        let type = body.headers["content-type"]?.lowercased() ?? "text/plain"
        let shortened = text.count > MailMessageParser.maximumTextCharacters ||
            !type.hasPrefix("text/plain") || body.remoteImagesBlocked > 0
        let origin = [message.occurrence.plannerKey, String(bodyReady),
                      String(message.date.timeIntervalSinceReferenceDate.bitPattern)]
            + ["from", "to", "cc", "reply-to", "message-id", "content-type"].map { body.headers[$0] ?? "" }
            + message.recipients.flatMap { [$0.name, $0.address] }
        return snapshot(id, .mail, origin, title, locator, text, partial: !bodyReady || shortened)
    }

    public static func event(_ event: CalendarEvent, id: UUID) -> SelectedSource? {
        guard !event.eventID.isEmpty, !event.title.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty,
              event.start.timeIntervalSinceReferenceDate.isFinite,
              event.end.timeIntervalSinceReferenceDate.isFinite, event.end >= event.start,
              event.occurrenceDate?.timeIntervalSinceReferenceDate.isFinite != false else { return nil }
        let origin = [event.eventID, event.occurrenceDate.map { String($0.timeIntervalSinceReferenceDate.bitPattern) } ?? "",
                      String(event.start.timeIntervalSinceReferenceDate.bitPattern),
                      String(event.end.timeIntervalSinceReferenceDate.bitPattern),
                      String(event.isFree), String(event.isAllDay), event.location ?? ""]
        let when = event.start.ISO8601Format() + " – " + event.end.ISO8601Format()
        let details = [event.title, when, event.isAllDay ? "All day" : nil,
                       event.location.map { "Location · " + $0 },
                       event.isFree ? "Free" : nil].compactMap { $0 }.joined(separator: "\n")
        return snapshot(id, .event, origin, event.title, event.calendarName, details)
    }

    public static func file(_ url: URL, id: UUID) async throws -> SelectedSource {
        guard url.isFileURL, (url.host ?? "").isEmpty || url.host == "localhost" else {
            throw ChatAttachmentError("Choose a local file.")
        }
        try Task.checkCancellation()
        let scoped = url.startAccessingSecurityScopedResource()
        defer { if scoped { url.stopAccessingSecurityScopedResource() } }
        let before = try metadata(url)
        let attachment = try await ChatAttachmentReader().read(url).get()
        try Task.checkCancellation()
        guard try metadata(url) == before else {
            throw ChatAttachmentError("The file changed while it was being read. Select it again.")
        }
        let plain = FindKind.of(url) == .text || FindKind.of(url) == .code ||
            ["csv", "tsv"].contains(url.pathExtension.lowercased())
        // Other formats may omit non-text content and scanned pages. Even
        // plain text can lose a trailing incomplete scalar during decoding.
        let partial = attachment.truncated || !plain || attachment.byteCount > FindExtractor.maxTextBytes ||
            attachment.byteCount != attachment.text.utf8.count
        guard let source = snapshot(id, .file, before, attachment.filename, "Extracted text",
                                    attachment.text, partial: partial) else {
            throw ChatAttachmentError("No readable text found.")
        }
        return source
    }

    private static func metadata(_ url: URL) throws -> [String] {
        let attributes = try FileManager.default.attributesOfItem(atPath: url.path)
        guard attributes[.type] as? FileAttributeType == .typeRegular,
              let modified = attributes[.modificationDate] as? Date,
              let size = attributes[.size] as? NSNumber,
              let inode = attributes[.systemFileNumber] as? NSNumber else {
            throw ChatAttachmentError("Choose a readable file.")
        }
        return [url.path, inode.stringValue, size.stringValue, String(modified.timeIntervalSinceReferenceDate.bitPattern)]
    }

    private static func snapshot(_ id: UUID, _ kind: SelectedSource.Kind, _ origin: [String],
                                 _ title: String, _ locator: String, _ text: String,
                                 partial: Bool = false) -> SelectedSource? {
        guard !text.utf8.contains(0), text.unicodeScalars.contains(where: { !$0.properties.isWhitespace }) else {
            return nil
        }
        // Length prefixes distinguish field boundaries. Never normalize the
        // quoted bytes before comparing a later reading to this revision.
        let fields = [kind.rawValue] + origin + [title, locator, text, String(partial)]
        let bytes = fields.map { "\($0.utf8.count):\($0)" }.joined()
        return SelectedSource(id: id, kind: kind, title: title, locator: locator, text: text,
                              revision: NoteReviewIndex.Draft.hash(bytes).base64EncodedString(), isPartial: partial)
    }
}
