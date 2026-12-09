import CryptoKit
import Foundation

/// The written summary's fingerprint: SHA-256 (hex) of its text as the note
/// body holds it now, formatting and ticks included. Stored when Quick writes
/// the summary, so a kind switch can tell whether the person changed it.
@MainActor
enum MeetingSummaryDigest {
    static func of(_ text: String) -> String {
        SHA256.hash(data: Data(text.utf8)).map { String(format: "%02x", $0) }.joined()
    }

    /// The digest of the summary the note holds now; nil without one.
    static func current(in noteID: UUID, writer: any MeetingNoteWriting) -> String? {
        writer.summaryText(in: noteID).map(of)
    }

    /// Whether the summary is still as Quick wrote it. A summary written
    /// before digests were stored (nil) counts as changed.
    static func isUnchanged(_ record: NoteRecording, noteID: UUID, writer: any MeetingNoteWriting) -> Bool {
        guard let stored = record.summaryDigestRawValue, let now = current(in: noteID, writer: writer) else { return false }
        return stored == now
    }
}
