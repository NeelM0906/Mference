import Foundation

/// What a recording is, so its summary has the right shape: a meeting gets
/// what happened, decisions and owned action items; a talk or lecture an
/// overview, key ideas, a takeaway and quotes; a memo a short summary and
/// to-dos. Detected from the transcript; the person can pick another.
public enum RecordingKind: String, Sendable, Hashable, Codable, CaseIterable {
    case meeting, talk, lecture, memo

    /// The switcher's label.
    public var label: String {
        switch self {
        case .meeting: "Meeting"
        case .talk: "Talk"
        case .lecture: "Lecture"
        case .memo: "Memo"
        }
    }

    /// Whether this kind's summary lists tasks (Add to To-dos).
    public var hasTasks: Bool { self == .meeting || self == .memo }
}

/// The detected kind and the short reason shown beside the switcher
/// ("One speaker, no tasks heard").
public struct RecordingKindDetection: Sendable, Hashable {
    public var kind: RecordingKind
    public var reason: String

    public init(kind: RecordingKind, reason: String) {
        self.kind = kind
        self.reason = reason
    }
}

/// Detects a recording's kind from cheap signals in its transcript: how many
/// voices really speak (by speaking time), how long it is, and whether it
/// has meeting language (decisions, asks, owners, dates) or teaching
/// language. No model runs; a wrong guess is one click on the switcher.
public enum RecordingKindDetector {
    /// Up to this long, one voice is a memo.
    static let memoLength: TimeInterval = 60
    /// Up to this long, one voice with reminders to itself is a memo (a
    /// short explainer without them is still a talk).
    static let memoWithTasksLength: TimeInterval = 5 * 60
    /// A voice counts as a speaker from this share of the speaking time.
    static let speakerShare = 0.1
    /// Meeting phrases a single-voice recording needs to read as a meeting
    /// (diarization can merge voices, so one label is not proof of one
    /// voice): at least this many, and one per `singleVoiceMeetingMinutes`
    /// of recording, so a long talk's stray asks do not add up to a meeting.
    static let singleVoiceMeetingHits = 4
    static let singleVoiceMeetingMinutes = 2.0
    /// Teaching phrases that make a one-voice recording a lecture.
    static let lectureHits = 3

    public static func detect(_ segments: [TranscriptSegment], recordedAsMeeting: Bool = false) -> RecordingKindDetection {
        let spoken = segments.filter { $0.isFinal && !$0.text.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty }
        guard !spoken.isEmpty else { return RecordingKindDetection(kind: .memo, reason: "Nothing was said") }
        let duration = (spoken.map(\.end).max() ?? 0) - (spoken.map(\.start).min() ?? 0)
        let speakers = speakerCount(spoken)
        let text = spoken.map(\.text).joined(separator: " ")
        let meeting = hits(meetingPatterns, in: text)
        let decisions = hits(decisionPatterns, in: text)
        let teaching = hits(teachingPatterns, in: text)
        let reminders = hits(memoPatterns, in: text)

        if speakers >= 2 {
            // A teacher with a few questions from the room is still a lecture.
            if teaching >= lectureHits * 2, dominantShare(spoken) >= 0.75, decisions == 0 {
                return RecordingKindDetection(kind: .lecture, reason: "One main speaker, teaching")
            }
            let heard = decisions > 0 ? "decisions heard" : (meeting > 0 ? "tasks heard" : "a conversation")
            return RecordingKindDetection(kind: .meeting, reason: "\(speakers) speakers, \(heard)")
        }
        // "Record meeting" on the Mac's microphone hears a room as one voice:
        // the person said it is a meeting, unless it reads as teaching.
        if recordedAsMeeting {
            if teaching >= lectureHits * 2, decisions == 0 {
                return RecordingKindDetection(kind: .lecture, reason: "One main speaker, teaching")
            }
            return RecordingKindDetection(kind: .meeting, reason: "Recorded as a meeting")
        }
        let needed = max(singleVoiceMeetingHits, Int((duration / 60 / singleVoiceMeetingMinutes).rounded(.up)))
        if meeting + decisions >= needed {
            return RecordingKindDetection(kind: .meeting, reason: decisions > 0 ? "Decisions and tasks heard"
                                                                                : "Tasks and asks heard")
        }
        if duration <= memoLength || (duration <= memoWithTasksLength && reminders > 0) {
            return RecordingKindDetection(kind: .memo, reason: reminders + meeting > 0 ? "Short, one speaker, tasks heard"
                                                                                       : "Short, one speaker")
        }
        if teaching >= lectureHits {
            return RecordingKindDetection(kind: .lecture, reason: "One speaker, teaching")
        }
        return RecordingKindDetection(kind: .talk, reason: meeting > 0 ? "One speaker, few tasks heard"
                                                                       : "One speaker, no tasks heard")
    }

    /// Voices with at least `speakerShare` of the speaking time.
    static func speakerCount(_ segments: [TranscriptSegment]) -> Int {
        let times = speakingTimes(segments)
        let total = times.values.reduce(0, +)
        guard total > 0 else { return Set(segments.map(\.speakerID)).count }
        return times.values.filter { $0 / total >= speakerShare }.count
    }

    static func dominantShare(_ segments: [TranscriptSegment]) -> Double {
        let times = speakingTimes(segments)
        let total = times.values.reduce(0, +)
        return total > 0 ? (times.values.max() ?? 0) / total : 1
    }

    private static func speakingTimes(_ segments: [TranscriptSegment]) -> [String: TimeInterval] {
        var times: [String: TimeInterval] = [:]
        for segment in segments { times[segment.speakerID, default: 0] += max(0.1, segment.end - segment.start) }
        return times
    }

    static func hits(_ patterns: [NSRegularExpression], in text: String) -> Int {
        let range = NSRange(text.startIndex..., in: text)
        return patterns.reduce(0) { $0 + $1.numberOfMatches(in: text, range: range) }
    }

    private static func compile(_ patterns: [String]) -> [NSRegularExpression] {
        patterns.compactMap { try? NSRegularExpression(pattern: "\\b(?:" + $0 + ")\\b", options: [.caseInsensitive]) }
    }

    /// Asks, owners and dates: people dividing up work.
    static let meetingPatterns = compile([
        "action items?", "next steps?", "follow up", "deadline", "can you", "could you", "would you mind",
        "will you", "i'll (?:also |then |just )?(?:send|take|do|check|write|draft|look into|follow|ping|update|fix|book|share)",
        "you'll (?:send|take|do|check|write|draft|look into|follow|ping|update|fix|book|share|handle|own)",
        "by (?:monday|tuesday|wednesday|thursday|friday|tomorrow|end of (?:the )?(?:day|week)|next week)",
        "on the agenda", "any updates?", "who(?:'s| is) (?:taking|doing|owning)", "let's (?:move|go with|ship|do|meet|schedule|push)",
    ])

    /// Choices made together.
    static let decisionPatterns = compile([
        "we(?:'ve| have)? decided", "(?:we|we've|everyone|all|it's|that's) agreed", "agreed on",
        "(?:the|our|final) decision (?:is|was|to)", "made (?:a|the) decision", "let's go with", "we'll go with",
        "so we're (?:going|doing)", "sign(?:ed)? off",
    ])

    /// A teacher's language.
    static let teachingPatterns = compile([
        "today we(?:'re| are| will|'ll) (?:cover|look at|learn|talk about|discuss)", "lecture", "chapter",
        "homework", "assignment", "exam", "problem set", "textbook", "syllabus", "theorem", "equation",
        "definition", "by definition", "for example", "students?", "in this course", "last (?:week|class|time) we",
        "on the board", "this slide", "write (?:this|that) down", "quiz",
    ])

    /// Reminders to oneself: first person, or a note that starts with the
    /// verb ("Need to renew the passport"). "You have to" and "we need to"
    /// explain or plan, so they do not count.
    static let memoPatterns = compile([
        "remind me", "remember to", "don't forget", "note to self", "to-?do", "pick up", "buy",
        "i (?:really |still |also )?(?:need|have) to", "i've got to", "i gotta",
        "(?<![\\p{L}'] )(?:need|have) to",
    ])
}
