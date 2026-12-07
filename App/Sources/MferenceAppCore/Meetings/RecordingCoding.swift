import Foundation

// The meeting layer's reading and writing of `NoteRecording`'s JSON fields
// (spec 8.1). The values are the speech contract's Codable types; only
// `Meetings/` writes `transcriptJSON`, `speakersJSON` and `gapsJSON`.

extension NoteRecording {
    /// The saved segments, in recording-time order. Unreadable data reads as empty.
    public var segments: [TranscriptSegment] {
        get { RecordingCoding.decode([TranscriptSegment].self, from: transcriptJSON) ?? [] }
        set { transcriptJSON = RecordingCoding.encode(newValue) }
    }

    /// A file's speakers read as "Speaker 1", "Speaker 2", … (never
    /// "Others": a file has no "You"), so a solo talk shows one named,
    /// renameable speaker and the summary uses the same names.
    public var speakers: [SpeakerInfo] {
        get {
            let stored = RecordingCoding.decode([SpeakerInfo].self, from: speakersJSON) ?? []
            // A summary written before kinds used the stored names; keep them
            // until it is written again, so renames find them.
            let writtenBeforeKinds = summaryState == .written && detectedKindRawValue == nil
            return sourceFileName == nil || writtenBeforeKinds ? stored : RecordingSpeakers.fileNames(stored)
        }
        set { speakersJSON = RecordingCoding.encode(newValue) }
    }

    /// The kind the transcript was detected as, when it has been.
    public var detectedKind: RecordingKind? {
        get { detectedKindRawValue.flatMap(RecordingKind.init(rawValue:)) }
        set { detectedKindRawValue = newValue?.rawValue }
    }

    /// The kind the person picked on the switcher; nil follows the detected one.
    public var chosenKind: RecordingKind? {
        get { summaryKindRawValue.flatMap(RecordingKind.init(rawValue:)) }
        set { summaryKindRawValue = newValue?.rawValue }
    }

    public var gaps: [RecordingGap] {
        get { RecordingCoding.decode([RecordingGap].self, from: gapsJSON) ?? [] }
        set { gapsJSON = RecordingCoding.encode(newValue) }
    }

    public var tracks: [RecordedTrack] {
        get { RecordingCoding.decode([RecordedTrack].self, from: tracksJSON) ?? [] }
        set { tracksJSON = RecordingCoding.encode(newValue) }
    }
}

enum RecordingCoding {
    static func encode<Value: Encodable>(_ value: Value) -> Data? {
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.sortedKeys]
        return try? encoder.encode(value)
    }

    static func decode<Value: Decodable>(_ type: Value.Type, from data: Data?) -> Value? {
        guard let data else { return nil }
        return try? JSONDecoder().decode(type, from: data)
    }
}

/// Names for a recording's speakers.
public enum RecordingSpeakers {
    /// A file's speakers: the speaker pass's default names ("Speaker 2", …,
    /// numbered after "You" for meetings) renumbered from 1 when none was
    /// renamed, and the unlabelled voice ("Others") named after them.
    public static func fileNames(_ speakers: [SpeakerInfo]) -> [SpeakerInfo] {
        var result = speakers
        let labelled = result.indices.filter { result[$0].id != SpeakerInfo.youID && result[$0].id != SpeakerInfo.othersID }
        let allDefault = labelled.allSatisfy { result[$0].name == "Speaker \(result[$0].colorIndex + 1)" }
        if allDefault {
            for (number, index) in labelled.enumerated() { result[index].name = "Speaker \(number + 1)" }
        }
        if let others = result.firstIndex(where: { $0.id == SpeakerInfo.othersID && $0.name == SpeakerInfo.others.name }) {
            let taken = Set(result.map(\.name))
            var number = labelled.count + 1
            while taken.contains("Speaker \(number)") { number += 1 }
            result[others].name = "Speaker \(number)"
        }
        return result
    }
}
