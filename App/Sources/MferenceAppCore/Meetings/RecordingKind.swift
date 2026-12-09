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
/// voices really speak (by speaking time), how long it is, whether it has
/// meeting language (decisions, asks, owners, dates) or teaching language,
/// and whether people talk back and forth all through it (the speaker pass
/// can merge every voice of a meeting into one). No model runs; a wrong
/// guess is one click on the switcher.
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
    /// Back-and-forth (short replies, questions answered, "should we") that
    /// makes a one-voice recording a meeting: at least `conversationHits`,
    /// at least `conversationPerMinute` on average, and in at least
    /// `conversationQuarters` of the recording's four quarters of time, so
    /// a talk's questions from the audience at the end do not count. People
    /// deciding things together answer each other several times a minute; a
    /// speaker who checks in ("Does that make sense?" "Okay.") or asks and
    /// answers their own question does so every few minutes. One cue every
    /// two minutes, spread through the recording, sits between the two.
    static let conversationHits = 4
    static let conversationPerMinute = 0.5
    static let conversationQuarters = 3
    /// Shorter recordings are left to the other signals.
    static let conversationMinimumLength: TimeInterval = 2 * 60
    /// A long one-voice recording leans to a meeting when two of three
    /// things are heard: `peopleAddressed` or more people spoken to by name
    /// (`addressedPeople`), in `conversationQuarters` of the four quarters
    /// (a host and a guest are two; a talk thanks its host and takes
    /// questions by name only at its edges); someone asked to do or answer something ("could
    /// you", "did you get", "you said") at least `askedPerMinute` on
    /// average, in `conversationQuarters` of the four quarters; and
    /// `meetingWordKinds` or more kinds of words a meeting uses about itself
    /// (agenda, action item, by Friday, next meeting). Real meeting speech is
    /// too uneven for the back-and-forth cues, but these survive a merged
    /// voice. A talk speaks to its audience and an interviewer to one guest,
    /// so one alone is not enough. A wrong guess is one click, and a meeting
    /// read as a talk loses its tasks, so a long recording leans this way.
    static let peopleMinimumLength: TimeInterval = 15 * 60
    static let peopleAddressed = 3
    static let askedPerMinute = 0.2
    static let meetingWordKinds = 2

    public static func detect(_ segments: [TranscriptSegment], recordedAsMeeting: Bool = false) -> RecordingKindDetection {
        let spoken = segments.filter { $0.isFinal && !$0.text.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty }
        guard !spoken.isEmpty else { return RecordingKindDetection(kind: .memo, reason: "Nothing was said") }
        let duration = (spoken.map(\.end).max() ?? 0) - (spoken.map(\.start).min() ?? 0)
        let speakers = speakerCount(spoken)
        let text = spoken.map(\.text).joined(separator: " ")
        let meeting = hits(meetingPatterns, in: text)
        let decisions = hits(decisionPatterns, in: text)
        // Everyday words a lecture also uses count only beside clear teaching words.
        let strongTeaching = hits(teachingPatterns, in: text)
        let teaching = strongTeaching > 0 ? strongTeaching + hits(everydayTeachingPatterns, in: text) : 0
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
        let isMemoLength = duration <= memoLength || (duration <= memoWithTasksLength && reminders > 0)
        // Plenty of teaching and nobody deciding or asking: a lecture, even
        // with questions from the room (a short note to self stays a memo).
        if !isMemoLength, teaching >= lectureHits * 2, decisions == 0, meeting == 0 {
            return RecordingKindDetection(kind: .lecture, reason: "One speaker, teaching")
        }
        let needed = max(singleVoiceMeetingHits, Int((duration / 60 / singleVoiceMeetingMinutes).rounded(.up)))
        if meeting + decisions >= needed {
            return RecordingKindDetection(kind: .meeting, reason: decisions > 0 ? "Decisions and tasks heard"
                                                                                : "Tasks and asks heard")
        }
        if isConversation(spoken, duration: duration) {
            return RecordingKindDetection(kind: .meeting, reason: "A conversation heard")
        }
        if readsAsPeopleMeeting(spoken, duration: duration, text: text, teaching: teaching) {
            return RecordingKindDetection(kind: .meeting, reason: "Several people heard")
        }
        if isMemoLength {
            return RecordingKindDetection(kind: .memo, reason: reminders + meeting > 0 ? "Short, one speaker, tasks heard"
                                                                                       : "Short, one speaker")
        }
        if teaching >= lectureHits {
            return RecordingKindDetection(kind: .lecture, reason: "One speaker, teaching")
        }
        return RecordingKindDetection(kind: .talk, reason: meeting > 0 ? "One speaker, few tasks heard"
                                                                       : "One speaker, no tasks heard")
    }

    /// Whether a long one-voice recording sounds like several people meeting
    /// (`peopleMinimumLength`). A teacher calls on students by name, asks
    /// them things and sets dates, so teaching needs one more kind of
    /// meeting word to lean this way.
    static func readsAsPeopleMeeting(_ segments: [TranscriptSegment], duration: TimeInterval, text: String,
                                     teaching: Int) -> Bool {
        guard duration >= peopleMinimumLength, let start = segments.map(\.start).min() else { return false }
        let kinds = meetingVocabulary.filter { matches($0, text) }.count
        let meetingWords = kinds >= meetingWordKinds
        if teaching >= lectureHits, kinds < meetingWordKinds + 1 { return false }
        let addresses = addressed(segments)
        let people = Set(addresses.map(\.name)).count >= peopleAddressed
            && Set(addresses.map { min(3, Int(($0.at - start) / (duration / 4))) }).count >= conversationQuarters
        let askedAt = segments.filter { matches(askedSomeone, $0.text) }.map(\.start)
        let quarters = Set(askedAt.map { min(3, Int(($0 - start) / (duration / 4))) })
        let asked = Double(askedAt.count) / (duration / 60) >= askedPerMinute && quarters.count >= conversationQuarters
        return [people, asked, meetingWords].filter { $0 }.count >= 2
    }

    /// The people spoken to by name, with the number of turns each is
    /// addressed in: a name before a request or question to them ("<name>,
    /// could you ...", "<name> you said ...", "<name> how many ..."), after a
    /// greeting or thanks ("Thanks <name>"), or closing a question after a
    /// comma ("..., <name>?"). Words that open a sentence or exclaim are not
    /// names ("As you can see", "Interesting, can you ..."), a surname after a
    /// title is not another person, and a name only mentioned does not count
    /// ("our guest, <name>.").
    static func addressedPeople(_ segments: [TranscriptSegment]) -> [String: Int] {
        addressed(segments).reduce(into: [:]) { $0[$1.name, default: 0] += 1 }
    }

    /// Each turn in which someone is spoken to by name: who, and when.
    static func addressed(_ segments: [TranscriptSegment]) -> [(name: String, at: TimeInterval)] {
        var turns: [(name: String, at: TimeInterval)] = []
        for segment in segments {
            let text = segment.text
            var names = Set<String>()
            for pattern in addressPatterns {
                for match in pattern.matches(in: text, range: NSRange(text.startIndex..., in: text)) {
                    guard let range = Range(match.range(at: 1), in: text) else { continue }
                    let name = String(text[range])
                    if !notNames.contains(name.lowercased()) { names.insert(name) }
                }
            }
            turns += names.sorted().map { (name: $0, at: segment.start) }
        }
        return turns
    }

    private static let addressPatterns: [NSRegularExpression] = [
        "(?:^|[.!?,;]\\s+)(?<!\\b(?:Dr|Mr|Mrs|Ms|Mx|Prof|St)\\.\\s)(\\p{Lu}\\p{Ll}+),?\\s+(?:(?:can|could|would|will|do|did|are|have) you\\b|you (?:said|mentioned|were saying)\\b|how (?:many|much|is|are|was|did)\\b|what (?:do|did|is)\\b)",
        "\\b(?:[Tt]hanks|[Tt]hank you|[Hh]i|[Hh]ey|[Mm]orning|[Ss]orry),?\\s+(\\p{Lu}\\p{Ll}+)\\b",
        ",\\s+(\\p{Lu}\\p{Ll}+)\\?",
    ].map { try! NSRegularExpression(pattern: $0) }

    /// Capitalised words that start or close a sentence but name no one.
    private static let notNames: Set<String> = [
        "okay", "ok", "so", "yeah", "yes", "yep", "no", "nope", "right", "well", "sure", "great", "alright", "and",
        "but", "or", "um", "uh", "oh", "mm", "hmm", "now", "then", "also", "sorry", "thanks", "thank", "hey", "hi",
        "actually", "honestly", "basically", "anyway", "maybe", "perhaps", "because", "if", "when", "what", "how",
        "why", "who", "where", "which", "it", "this", "that", "these", "those", "there", "here", "today", "tomorrow",
        "tonight", "yesterday", "everyone", "everybody", "anyone", "someone", "all", "both", "we", "they", "he",
        "she", "you", "guys", "folks", "please", "can", "could", "would", "do", "did", "are", "is", "have", "has",
        "was", "were", "will", "just", "like", "imagine", "look", "listen", "let", "good", "fine", "cool", "perfect",
        "lovely", "brilliant", "wow", "aw", "done", "again", "too", "though", "first", "next", "last", "as", "once",
        "sometimes", "say", "suppose", "since", "while", "unless", "before", "after", "whether", "wait", "see",
        "hopefully", "obviously", "usually", "exactly", "absolutely", "really", "ah", "erm", "even", "only",
        "until", "every", "each", "some", "most", "many", "much", "more", "lord", "god", "father", "second",
        "third", "fourth", "finally", "lastly", "still", "remember", "historically", "class", "mr", "mrs", "ms",
        "dr", "doctor", "professor", "prof", "sir", "madam", "miss", "interesting", "fascinating", "amazing",
        "awesome", "nice", "excellent", "wonderful", "incredible", "hm", "mhm", "huh", "yup", "guess", "think",
        "not", "never", "true", "totally", "gotcha", "ooh", "ahh", "monday",
        "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday", "january", "february", "march", "april",
        "may", "june", "july", "august", "september", "october", "november", "december",
    ]

    /// Someone asked to do or answer something, or answered back: "could
    /// you", "did you get", "do you mind", "you said". A speaker asks an
    /// audience things too ("Did you know ...", "How do you ...", "What do
    /// you think ...", "Are you with me?", "Can you see ..."), so those are
    /// left out.
    private static let askedSomeone = try! NSRegularExpression(
        pattern: "\\b(?:you (?:said|mentioned|were saying)|(?:can|could|would) you(?!,? (?:imagine|believe|see|all|guess|picture|think))|did you(?!,? (?:know|ever|notice|hear|see))|do you (?:have|want|mind)(?! any questions)|are you (?:okay|free|able|around|happy|still on|on)|you're right|your point)\\b",
        options: [.caseInsensitive])

    /// Words a meeting uses about itself and its work.
    /// Everyday words a talk or lecture also uses ("recap", "next step",
    /// "deadline") are left out.
    static let meetingVocabulary = compile([
        "(?:the|today's|our|this week's|on the|next on the) agenda", "action items?", "action points?",
        "next meeting", "last meeting", "take the minutes", "minutes from (?:the|last)", "any other business",
        "status (?:on|update)", "(?:any|a|the|main|big|other) blockers?",
        "by (?:monday|tuesday|wednesday|thursday|friday|end of (?:the )?(?:day|week))", "circle back",
        "take (?:that|this|it) offline", "(?:daily|the|our|today's) stand-?up",
        "who(?:'s| is| can)? (?:owns?|taking|own) (?:that|this|it)",
    ])

    /// Whether people talk back and forth all through the recording, by the
    /// cues a merged voice still shows (`conversationTimes`).
    static func isConversation(_ segments: [TranscriptSegment], duration: TimeInterval) -> Bool {
        guard duration >= conversationMinimumLength, let start = segments.map(\.start).min() else { return false }
        let times = conversationTimes(segments)
        guard times.count >= conversationHits, Double(times.count) / (duration / 60) >= conversationPerMinute
        else { return false }
        let quarters = Set(times.map { min(3, Int(($0 - start) / (duration / 4))) })
        return quarters.count >= conversationQuarters
    }

    /// When the cues of a conversation are heard: a short agreeing reply on
    /// its own ("Yes.", "Sounds good."), an answer right after a question
    /// ("Do we have one?" "No, …"), or a question to the group about what to
    /// do ("Should we …?"); a question and its answer count once. A
    /// speaker's own "Okay." or "Right?" between points counts only as the
    /// reply to a question just asked.
    static func conversationTimes(_ segments: [TranscriptSegment]) -> [TimeInterval] {
        let ordered = segments.sorted { $0.start < $1.start }
        var times: [TimeInterval] = []
        var askedTheGroup = false
        for (index, segment) in ordered.enumerated() {
            let text = segment.text.trimmingCharacters(in: .whitespacesAndNewlines)
            let isQuestion = text.hasSuffix("?")
            let followsQuestion = index > 0
                && ordered[index - 1].text.trimmingCharacters(in: .whitespacesAndNewlines).hasSuffix("?")
            let replies = !isQuestion && (isAgreement(text) || (followsQuestion && isReply(text)))
            let answers = followsQuestion && matches(answerLead, text) && !askedTheGroup
            let asks = isQuestion && matches(groupQuestion, text)
            if replies || answers || asks {
                times.append(segment.start)
            }
            askedTheGroup = asks
        }
        return times
    }

    /// One to three words, all of them a short reply ("Okay.", "Great.").
    static func isReply(_ text: String) -> Bool {
        let tokens = words(text)
        return (1...3).contains(tokens.count)
            && withoutPhrases(tokens).allSatisfy { replyWords.contains($0) || agreementWords.contains($0) }
    }

    /// One to three words of agreement or answer ("Yeah.", "Makes sense.",
    /// "No."), which a speaker does not say to themselves between points.
    static func isAgreement(_ text: String) -> Bool {
        let tokens = words(text)
        return (1...3).contains(tokens.count) && withoutPhrases(tokens).allSatisfy(agreementWords.contains)
    }

    private static func words(_ text: String) -> [String] {
        text.lowercased().split { !$0.isLetter && $0 != "-" && $0 != "'" }.map(String.init)
    }

    /// The words left once the agreeing phrases ("makes sense") are taken out.
    private static func withoutPhrases(_ words: [String]) -> [String] {
        var rest = " " + words.joined(separator: " ") + " "
        for phrase in agreementPhrases { rest = rest.replacingOccurrences(of: " \(phrase) ", with: " ") }
        return rest.split(separator: " ").map(String.init)
    }

    private static let agreementWords: Set<String> = [
        "yeah", "yes", "yep", "yup", "sure", "exactly", "mhm", "mm-hmm", "uh-huh", "agreed", "true", "totally",
        "absolutely", "no", "nope",
    ]
    private static let agreementPhrases = ["got it", "sounds good", "makes sense", "fair enough"]

    /// Words a speaker also says to themselves between points.
    private static let replyWords: Set<String> = ["okay", "ok", "right", "cool", "great", "good", "perfect", "alright", "oh"]

    private static func matches(_ pattern: NSRegularExpression, _ text: String) -> Bool {
        pattern.firstMatch(in: text, range: NSRange(text.startIndex..., in: text)) != nil
    }

    /// How a reply to a question starts ("Yes, …", "I think …", "Maybe").
    /// "Well", "So" and "We can" are left out: a speaker answers their own
    /// question with them.
    private static let answerLead = try! NSRegularExpression(
        pattern: "^(?:yes|yeah|yep|no|nope|sure|i think|i guess|i'd say|maybe|probably|not yet|i can|i'll|i will|honestly|definitely|absolutely)\\b",
        options: [.caseInsensitive])

    /// A question to the group about what to do, at the start of a sentence
    /// ("Should we …?"); "Can we …?" is as often a speaker's own question.
    private static let groupQuestion = try! NSRegularExpression(
        pattern: "(?:^|[.!?]\\s+)(?:so,? |okay,? |and |but )?(?:should|shall) we\\b",
        options: [.caseInsensitive])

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
        "homework", "exam", "problem set", "textbook", "syllabus", "theorem", "equation",
        "students?", "in this course", "last class we", "on the board", "write (?:this|that) down", "quiz",
    ])

    /// Words a lecture uses that anyone explaining or planning also says:
    /// they count only beside `teachingPatterns`.
    static let everydayTeachingPatterns = compile([
        "assignment", "definition", "by definition", "for example", "last (?:week|time) we", "this slide",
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
