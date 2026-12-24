import Foundation
import SwiftData
import Testing
@testable import MferenceAppCore

/// Recording kinds in Notes: detection from fixture transcripts (a talk, a
/// three-person meeting, a one-minute memo, a lecture, and a two-voice
/// meeting the speaker pass merged into one), each kind's JSON parsed
/// strictly, quotes kept only when the transcript holds them, map-reduce
/// in a kind's shape, the switcher's pick persisting, the blocks each kind
/// writes, file speakers named, and renames reaching the summary. Model-free.
@MainActor
@Suite struct RecordingKindTests {
    nonisolated static let start = Date(timeIntervalSince1970: 1_795_082_520)

    // MARK: Fixture transcripts

    /// Lines spread evenly over `duration`, cycling through `speakers`.
    static func transcript(_ lines: [String], speakers: [String], duration: TimeInterval,
                           track: TrackKind = .file) -> [TranscriptSegment] {
        let step = duration / Double(max(lines.count, 1))
        return lines.enumerated().map { index, text in
            TranscriptSegment(track: track, start: Double(index) * step, end: Double(index) * step + step * 0.9,
                              speakerID: speakers[index % speakers.count], text: text, isFinal: true)
        }
    }

    /// An 18-minute explainer: one voice, no tasks.
    static let talkLines = [
        "Tonight I want to explain why sleep is when the brain decides what to keep.",
        "During deep sleep the hippocampus replays the day's experiences.",
        "Sleep isn't the absence of learning. It's the second half of it.",
        "The useful memories are handed to the cortex for long-term storage.",
        "REM sleep then links them to older memories, which is where insight comes from.",
        "In one study a ninety minute nap recovered about half the benefit of a full night.",
        "Alcohol and late caffeine cut REM more than they cut total sleep time.",
        "So cramming the night before leaves facts learned but poorly connected.",
        "You can't bank sleep, but you can protect the part that matters.",
        "The bigger lesson is to study earlier in the day and protect the second half of the night.",
    ]
    static var talk: [TranscriptSegment] { transcript(talkLines, speakers: [SpeakerInfo.othersID], duration: 18 * 60) }

    /// A 32-minute meeting with three voices.
    static var meeting: [TranscriptSegment] {
        transcript([
            "If we ship on the third, nobody outside has seen onboarding.",
            "Then let's take two weeks and run it with ten people.",
            "Agreed, we'll go with the seventeenth.",
            "The pricing page still shows last year's plans.",
            "I'll fix the pricing page before the beta.",
            "Can you recruit ten beta users by Friday?",
            "Sure. Who is taking the press list?",
            "I'll hold the press list until the date is confirmed.",
            "Any updates on the onboarding copy?",
        ], speakers: ["speaker-0", "speaker-1", "speaker-2"], duration: 32 * 60)
    }

    /// A one-minute voice memo.
    static var memo: [TranscriptSegment] {
        transcript(["Remind me to buy dog food and call the vet about Friday.",
                    "Also don't forget the groceries for the weekend."],
                   speakers: [SpeakerInfo.youID], duration: 60, track: .microphone)
    }

    /// A 50-minute lecture, one voice.
    static var lecture: [TranscriptSegment] {
        transcript([
            "Today we'll cover the second chapter on eigenvalues.",
            "Last week we defined a linear map; by definition it preserves addition.",
            "For example, take the equation A x equals lambda x.",
            "This theorem tells us when a matrix can be diagonalised.",
            "Write this down, it will be on the exam.",
            "Your homework is problem set four from the textbook.",
        ], speakers: [SpeakerInfo.othersID], duration: 50 * 60)
    }

    /// The review's case: two voices the speaker pass merged into "Others".
    static var mergedMeeting: [TranscriptSegment] {
        transcript([
            "So the booking at Casa do Lago is for twelve people.",
            "Can you send Memmo the menu by Friday?",
            "Yes, I'll send it tonight. We agreed on the set menu, right?",
            "Agreed. And could you check the deposit with the restaurant?",
            "I'll check it tomorrow and follow up with everyone.",
            "Great, let's go with the earlier time then.",
        ], speakers: [SpeakerInfo.othersID], duration: 9 * 60)
    }

    /// The review's own recordings, as their scripts read (2026-12-06): a
    /// 2 min 42 s explainer, and a 72 s two-person meeting the speaker pass
    /// labelled as one voice.
    static var reviewExplainer: [TranscriptSegment] {
        transcript([
            "So here's a question that sounds simple: how long is a day? You'd think the answer is twenty four hours.",
            "But the Earth doesn't actually care about our clocks. Its spin is slowing down, very gradually.",
            "Then in nineteen sixty seven scientists redefined the second using atomic clocks.",
            "The fix, introduced in nineteen seventy two, was the leap second.",
            "Here's the problem. Computers hate this. A minute with sixty one seconds breaks assumptions.",
            "For the first time, we might need a negative leap second, where a second is skipped.",
            "So in twenty twenty two, the world's timekeepers voted to stop adding leap seconds by twenty thirty five.",
            "The bigger lesson is kind of beautiful. Our sense of time came from the sky.",
        ], speakers: [SpeakerInfo.othersID], duration: 162)
    }

    static var reviewMeeting: [TranscriptSegment] {
        transcript([
            "Okay, let's start. Main thing today is the Lisbon offsite in March.",
            "I got quotes from two hotels. I think Casa do Largo fits the budget.",
            "Agreed, let's go with Casa do Largo. Can you book it by Friday? They only hold the rooms until then.",
            "Yes, I'll book it Friday morning. What about flights?",
            "Let's let everyone book their own flights and expense them, with a cap of nine hundred dollars.",
            "Fair. Make it eleven hundred for the west coast. I'll send the policy to the team today.",
            "I'd keep it, but make it optional. Let's decide the agenda for the other days next Tuesday.",
            "Sounds good. I'll also check whether the hotel has a meeting room we can use for the workshop.",
        ], speakers: [SpeakerInfo.othersID], duration: 72)
    }

    // MARK: Detection

    @Test func theReviewRecordingsAreDetected() {
        #expect(RecordingKindDetector.detect(Self.reviewExplainer)
            == RecordingKindDetection(kind: .talk, reason: "One speaker, no tasks heard"))
        #expect(RecordingKindDetector.detect(Self.reviewMeeting).kind == .meeting)
        // The same meeting with both voices labelled.
        var labelled = Self.reviewMeeting
        for index in labelled.indices { labelled[index].speakerID = index.isMultiple(of: 2) ? "speaker-0" : "speaker-1" }
        #expect(RecordingKindDetector.detect(labelled) == RecordingKindDetection(kind: .meeting,
                                                                                 reason: "2 speakers, decisions heard"))
    }

    @Test func aShortReminderIsAMemoButAShortExplainerIsNot() {
        let reminder = Self.transcript(["Need to renew the passport and remind me to call the bank."],
                                       speakers: [SpeakerInfo.youID], duration: 150, track: .microphone)
        #expect(RecordingKindDetector.detect(reminder).kind == .memo)
        let explainer = Self.transcript(["Here is why the sky is blue: shorter wavelengths scatter more."],
                                        speakers: [SpeakerInfo.othersID], duration: 150)
        #expect(RecordingKindDetector.detect(explainer).kind == .talk)
        // "You have to" and "we need to" explain; they are not reminders to oneself.
        let obligations = Self.transcript(["Today I want to talk about memory. To see why, you have to read every weight for each token.",
                                           "So we need to measure memory before anything else."],
                                          speakers: [SpeakerInfo.othersID], duration: 150)
        #expect(RecordingKindDetector.detect(obligations).kind == .talk)
        let firstPerson = Self.transcript(["Okay. I need to email the landlord and I have to book the dentist."],
                                          speakers: [SpeakerInfo.youID], duration: 150, track: .microphone)
        #expect(RecordingKindDetector.detect(firstPerson).kind == .memo)
    }

    @Test func detectsEachFixtureKind() {
        let talk = RecordingKindDetector.detect(Self.talk)
        #expect(talk == RecordingKindDetection(kind: .talk, reason: "One speaker, no tasks heard"))
        let meeting = RecordingKindDetector.detect(Self.meeting)
        #expect(meeting == RecordingKindDetection(kind: .meeting, reason: "3 speakers, decisions heard"))
        #expect(RecordingKindDetector.detect(Self.memo).kind == .memo)
        #expect(RecordingKindDetector.detect(Self.lecture).kind == .lecture)
        #expect(RecordingKindDetector.detect(Self.mergedMeeting).kind == .meeting)
    }

    /// "Record meeting" on the Mac's microphone hears the room as one voice:
    /// it is still a meeting, unless it reads as teaching.
    @Test func aMeetingRecordedOnOneMicrophoneIsAMeeting() {
        let room = Self.transcript(Self.talkLines, speakers: [SpeakerInfo.youID], duration: 30 * 60, track: .microphone)
        #expect(RecordingKindDetector.detect(room).kind == .talk)
        #expect(RecordingKindDetector.detect(room, recordedAsMeeting: true)
                == RecordingKindDetection(kind: .meeting, reason: "Recorded as a meeting"))
        let short = Self.transcript(["Quick one: ship it Friday."], speakers: [SpeakerInfo.youID], duration: 40,
                                    track: .microphone)
        #expect(RecordingKindDetector.detect(short, recordedAsMeeting: true).kind == .meeting)
        let lecture = Self.lecture.map {
            TranscriptSegment(track: .microphone, start: $0.start, end: $0.end, speakerID: SpeakerInfo.youID,
                              text: $0.text, isFinal: true)
        }
        #expect(RecordingKindDetector.detect(lecture, recordedAsMeeting: true).kind == .lecture)
    }

    /// Everyday phrases ("you'll see", "decision trees") do not make a long
    /// one-voice talk a meeting, or a lecture with questions a meeting.
    @Test func everydayPhrasesDoNotMakeAMeeting() {
        let explainer = Self.transcript([
            "Tonight I'll walk through how recommendation systems rank what you see.",
            "You'll see that the first stage is just a cheap filter over millions of items.",
            "Then a second model scores the few hundred that are left.",
            "Many teams start with decision trees, because they are fast and easy to inspect.",
            "You'll notice the scores drift as people change what they click.",
            "So the models are retrained every night on the newest clicks.",
            "You'll also want a holdout group that never sees the new ranking.",
            "That is how you know whether a change helped at all.",
        ], speakers: [SpeakerInfo.othersID], duration: 40 * 60)
        #expect(RecordingKindDetector.detect(explainer).kind == .talk)
        var lecture = Self.lecture.map {
            TranscriptSegment(track: .file, start: $0.start, end: $0.end, speakerID: "professor", text: $0.text,
                              isFinal: true)
        }
        let end = lecture.map(\.end).max() ?? 0
        lecture.append(TranscriptSegment(track: .file, start: end, end: end + 6 * 60, speakerID: "student",
                                         text: "Is this like the decision trees from the last chapter?", isFinal: true))
        #expect(RecordingKindDetector.detect(lecture).kind == .lecture)
    }

    /// A 20-minute committee meeting the speaker pass heard as one voice:
    /// few phrases that assign work, but back-and-forth all through it
    /// (short replies, questions answered, "should we"), and a few words a
    /// lecture also uses ("for example", "assignment", "by definition").
    static var oneVoiceCommitteeMeeting: [TranscriptSegment] {
        transcript([
            "Okay, thanks for staying after school, this is the planning meeting for the spring fair.",
            "Yeah.",
            "First thing is the date. Should we keep the last Saturday in April?",
            "Yes, the hall is free that day, I checked with the office.",
            "Great.",
            "Then the stalls. Last year we had twelve and it felt crowded.",
            "Right.",
            "Do we want fewer stalls or a bigger space?",
            "I think a bigger space, we could use the field if it's dry.",
            "Okay.",
            "And if it rains we fall back to the hall, for example with the book stall inside.",
            "Makes sense.",
            "Who is doing the assignment of stalls to the classes?",
            "I can do that, I did it last year.",
            "Sure.",
            "Next is food. The bake sale was the biggest earner.",
            "Yeah, by definition it's the one everybody comes for.",
            "Can we add a drinks table next to it?",
            "Probably, but we'd need two more volunteers.",
            "Okay, I'll ask the parents' group.",
            "Right.",
            "Money. The float last year was two hundred.",
            "Is that enough?",
            "No, we ran out of change by noon.",
            "So three hundred this time.",
            "Agreed.",
            "Posters. Are we printing them or doing it online only?",
            "I'd say both, the printed ones still bring people in.",
            "Okay.",
            "The art club offered to design them.",
            "Perfect.",
            "Raffle prizes. We have four so far.",
            "Should we ask the shops on the high street?",
            "Yes, I can take a letter round on Monday.",
            "Great.",
            "Last thing, the clean-up rota.",
            "Do we need it this early?",
            "Yeah, people sign up faster when it's early.",
            "Okay, I'll put the sheet up.",
            "Thanks everyone, see you next week.",
        ], speakers: [SpeakerInfo.othersID], duration: 20 * 60)
    }

    /// A 40-minute talk with the audience's questions in its last quarter,
    /// all heard as one voice.
    static var talkWithQuestionsAtTheEnd: [TranscriptSegment] {
        let body = [
            "Tonight I want to explain how a weather forecast is actually made.",
            "It starts with millions of measurements taken every few hours.",
            "Stations on the ground report temperature, pressure and wind.",
            "Satellites add what the air is doing high above the oceans.",
            "Weather balloons go up twice a day and radio back what they meet.",
            "All of that is fed into a model of the whole atmosphere.",
            "The model splits the air into a grid of boxes, kilometres wide.",
            "In each box it solves the equations for how air moves and warms.",
            "So why can't we just measure everything and be done?",
            "Because the atmosphere is chaotic, and small errors grow.",
            "A difference of a tenth of a degree today can change a storm next week.",
            "That is why forecasters run the model many times, not once.",
            "Each run starts from slightly different measurements.",
            "When the runs agree, the forecast is confident.",
            "When they spread out, the forecast says so with a lower chance.",
            "That is what a seventy percent chance of rain really means.",
            "Seven in ten of the runs had rain over your area.",
            "Forecasters still look at the runs themselves before publishing.",
            "They know where the model tends to be too warm or too dry.",
            "Mountains and coasts are where the grid struggles most.",
            "Local effects there are smaller than one box.",
            "Better computers have made the boxes smaller every decade.",
            "A five day forecast today is as good as a three day one was in the nineties.",
            "The biggest gains came from the satellites over the oceans.",
            "Most storms are born far from any weather station.",
            "There is still a limit, somewhere around two weeks.",
            "Past that, the chaos wins and the runs disagree completely.",
            "So trust the next few days, and treat the long range as a guide.",
            "And remember the chance of rain is about the runs, not the hours.",
            "That is how the forecast on your phone is made.",
        ]
        let questions = [
            "Thank you. I think we have time for a few questions.",
            "Yes, in the front?",
            "How far ahead can a forecast really be trusted?",
            "Good question. About a week for the broad pattern, less for rain at your street.",
            "Okay.",
            "Do we get better forecasts in summer or in winter?",
            "Winter, mostly, because the big systems move more predictably.",
            "Right.",
            "Are weather balloons still used?",
            "Yes, twice a day, all around the world. Thank you all for coming.",
        ]
        return transcript(body, speakers: [SpeakerInfo.othersID], duration: 30 * 60)
            + transcript(questions, speakers: [SpeakerInfo.othersID], duration: 10 * 60).map {
                TranscriptSegment(track: $0.track, start: $0.start + 30 * 60, end: $0.end + 30 * 60,
                                  speakerID: $0.speakerID, text: $0.text, isFinal: true)
            }
    }

    /// The speaker pass can merge everyone in a long meeting into one
    /// voice: the back-and-forth all through it still reads as a meeting,
    /// and words a lecture also uses do not make it one.
    @Test func aLongMeetingHeardAsOneVoiceIsAMeeting() {
        let detection = RecordingKindDetector.detect(Self.oneVoiceCommitteeMeeting)
        #expect(detection == RecordingKindDetection(kind: .meeting, reason: "A conversation heard"))
    }

    /// A few questions from the audience at the end of a talk: still a talk
    /// (too few to be a conversation; the next test fills the last quarter).
    @Test func aTalkWithQuestionsAtTheEndIsATalk() {
        #expect(RecordingKindDetector.detect(Self.talkWithQuestionsAtTheEnd).kind == .talk)
    }

    /// Questions answered one after another, but only in the last quarter:
    /// enough of them to pass the rate, so it is the spread that keeps the
    /// talk a talk.
    @Test func aTalkWithManyQuestionsAtTheEndIsATalk() {
        let body = Array(Self.talkWithQuestionsAtTheEnd.prefix(30))
        let pairs = (1...24).flatMap { number in
            ["Could the models ever see a month ahead, question \(number)?",
             "No, not with the chaos in the air, but the averages help."]
        }
        let questions = Self.transcript(pairs, speakers: [SpeakerInfo.othersID], duration: 10 * 60).map {
            TranscriptSegment(track: $0.track, start: $0.start + 30 * 60, end: $0.end + 30 * 60,
                              speakerID: $0.speakerID, text: $0.text, isFinal: true)
        }
        let talk = body + questions
        let duration: TimeInterval = 40 * 60
        // The rate alone would call it a conversation ...
        #expect(Double(RecordingKindDetector.conversationTimes(talk).count) / (duration / 60)
            >= RecordingKindDetector.conversationPerMinute)
        // ... the quarters do not.
        #expect(!RecordingKindDetector.isConversation(talk, duration: duration))
        #expect(RecordingKindDetector.detect(talk).kind == .talk)
    }

    /// A lecturer's own "Okay." and "Right?" between points, and questions
    /// they answer themselves ("Can we simplify this?"), are not a
    /// conversation.
    @Test func aLecturersOwnOkaysDoNotMakeAMeeting() {
        let points = [
            "Welcome back, in this course we have been building up to energy in cells.",
            "Today is about how a plant turns light into sugar.",
            "The leaf takes in carbon dioxide through small openings.",
            "Water comes up from the roots through the stem.",
            "Light hits the green pigment and frees electrons.",
            "Those electrons drive a chain of small reactions.",
            "Can we simplify this? We can, with one equation.",
            "Six carbon dioxide and six water give one sugar and six oxygen.",
            "Can you see why the oxygen is a by-product?",
            "It comes from the water, not from the carbon dioxide.",
            "That surprised the people who first measured it.",
            "The sugar is then stored or burned for energy.",
            "At night the plant keeps burning sugar, but makes none.",
            "This is the part most people get wrong on the exam.",
            "Plants breathe all the time, they only make sugar in light.",
            "Shade plants make the most of very little light.",
            "Desert plants open their pores at night to save water.",
            "Both are variations on the same chain of reactions.",
            "Read the next chapter before Thursday.",
            "That is all for today.",
        ]
        let fillers = ["Okay.", "Right?", "Alright."]
        let lines = points.enumerated().flatMap { index, point in [point, fillers[index % fillers.count]] }
        let lecture = Self.transcript(lines, speakers: [SpeakerInfo.othersID], duration: 50 * 60)
        // Only the "Alright." after "Can you see why ...?" counts.
        #expect(RecordingKindDetector.conversationTimes(lecture).count == 1)
        #expect(RecordingKindDetector.detect(lecture).kind == .lecture)
    }

    /// A short note to self about coursework is a memo with its tasks, not
    /// a lecture, however many teaching words it has.
    @Test func aShortCourseworkNoteIsAMemo() {
        let note = Self.transcript([
            "Note to self: the homework is the chapter four problems and the quiz covers chapter three.",
            "The exam is on chapter five, and I need to buy the textbook.",
        ], speakers: [SpeakerInfo.othersID], duration: 25)
        #expect(RecordingKindDetector.detect(note).kind == .memo)
    }

    /// A speaker who asks "Should we ...?" and answers it at once, a few
    /// times through a talk, is not two people deciding.
    @Test func aTalkThatAsksAndAnswersItselfIsATalk() {
        var lines: [String] = []
        for index in 0..<24 {
            switch index % 8 {
            case 2: lines.append("So should we rewrite the whole importer from scratch?")
            case 3: lines.append("Probably not, and the reason is the tests we already have.")
            case 6: lines.append("How do we keep the old files readable?")
            case 7: lines.append("We can keep a small reader for the old format beside the new one.")
            default: lines.append("The importer reads each file once and keeps only what changed since last time.")
            }
        }
        let talk = Self.transcript(lines, speakers: [SpeakerInfo.othersID], duration: 12 * 60)
        #expect(RecordingKindDetector.detect(talk).kind == .talk)
    }

    /// "Does that make sense?" and the speaker's own "Okay." every few
    /// minutes of a lecture are not a conversation.
    @Test func aLecturersCheckInsDoNotMakeAMeeting() {
        // Three teaching words in all: few enough that the check-ins decide.
        let points = ["In this course the canal comes up again and again.",
                      "The canal opened trade between the two coasts.",
                      "It cut the voyage by weeks and moved the ports.",
                      "Towns on the old route shrank within a generation.",
                      "This will be on the exam.",
                      "The next chapter picks up the story after the war."]
        let lines = points.flatMap { [$0, "Does that make sense?", "Okay."] }
        let lecture = Self.transcript(lines, speakers: [SpeakerInfo.othersID], duration: 20 * 60)
        #expect(RecordingKindDetector.detect(lecture).kind == .lecture)
    }

    /// Lines timed by how long each takes to say (words), so turns land
    /// unevenly through the recording as they do in real speech.
    static func spokenAtLength(_ lines: [String], duration: TimeInterval) -> [TranscriptSegment] {
        let words = lines.map { Double($0.split(separator: " ").count) + 2 }
        let total = words.reduce(0, +)
        var start: TimeInterval = 0
        return zip(lines, words).map { line, count in
            let length = duration * count / total
            defer { start += length }
            return TranscriptSegment(track: .file, start: start, end: start + length * 0.95,
                                     speakerID: SpeakerInfo.othersID, text: line, isFinal: true)
        }
    }

    /// A 30-minute release meeting the speaker pass heard as one voice, as
    /// speech recognition writes it: fillers, replies run into longer turns,
    /// questions often without a question mark, names said without a comma.
    static var oneVoiceReleaseMeeting: [TranscriptSegment] {
        spokenAtLength([
            "Okay um so I think we can start, uh, the agenda is the release, the bug list and then, you know, hiring.",
            "Tomas, can you give us the, uh, the status on the release branch.",
            "Yeah so, um, the branch is cut, we're still seeing the crash on older phones, mm, about one in fifty launches I think.",
            "Right right. And did you, uh, did you get the logs from support.",
            "Some of them yeah, Ifeoma sent a batch yesterday, I haven't gone through all of it.",
            "Okay. Ifeoma do you think it's the same crash as last month or is it, like, a new one.",
            "Um honestly I think it's new, the stack is different, mm, it's in the image cache this time.",
            "Okay so that's, yeah, that's a blocker then. Who can, uh, who can own that.",
            "I can take it, I'll pair with Kenji on it if he's free.",
            "Yeah yeah I'm free after Wednesday, mm.",
            "Great. So action item, Tomas and Kenji on the image cache crash, and, um, we'll check in on it by Friday.",
            "Mm. Uh, sorry, one thing, the, the translations aren't in yet either.",
            "Oh right, Rhea you said the vendor was late again?",
            "They were, yeah, they promised Tuesday and then nothing, I chased them this morning.",
            "Okay. Um. Can you, like, give them a hard date, because we can't ship half translated.",
            "Sure, I'll tell them Thursday or we ship English only for those two languages.",
            "Mm-hm. Yeah that's fair.",
            "Okay, um, bug list. So there's, uh, forty one open, I went through them last night, most are small.",
            "Forty one, wow, okay.",
            "Yeah but like, thirty of them are cosmetic, you know, spacing and stuff.",
            "Kenji how many of those are yours, roughly.",
            "Uh, maybe ten? I can, um, I can do the spacing ones in a day probably.",
            "Okay good, let's, uh, put the cosmetic ones after the release then, unless they're on the first screen.",
            "Yeah, mm, the first screen ones should go in.",
            "So, uh, Rhea do you have a view on the onboarding one, the, the one where the button is hidden.",
            "I do, I think that one's actually serious, people can't get past it on the small phones.",
            "Okay, then that one's in. Um, Ifeoma can you add it to the release list.",
            "Done, yeah, it's on there.",
            "Mm. Okay. Hiring. Uh, we have two candidates for the support role, I talked to both.",
            "And, um, what did you think, like, is either of them good.",
            "The second one, I think, she's done support for a similar app, she was, uh, really calm with the scenario.",
            "Okay. Can we get her in for the, uh, the team interview next week.",
            "Yeah I'll set it up, Tomas you're in that one right.",
            "Yep, I'm in, just not Monday.",
            "Okay, so not Monday. Um. Anything else, any other business.",
            "Uh, just, the offsite, are we still, you know, doing it in March.",
            "I think so, yeah, I'll confirm at the next meeting, I need to check the budget first.",
            "Okay, mm, okay. So, uh, recap, crash to Tomas and Kenji, translations Rhea by Thursday, cosmetic bugs after release, interview next week.",
            "Sounds good.",
            "Great, thanks everyone, um, I'll send the minutes round this afternoon.",
        ], duration: 30 * 60)
    }

    /// A 24-minute volunteer rota call heard as one voice: people addressed
    /// by name and asked things all through it, but few meeting words.
    static var oneVoiceRotaCall: [TranscriptSegment] {
        spokenAtLength([
            "Hi everyone, um, thanks for dialing in, I know it's late.",
            "So, uh, the main thing is the Saturday shifts at the food bank, we're short again.",
            "Marisol you did the last two Saturdays, right, are you okay to do another.",
            "I can do the morning, um, not the afternoon, my daughter has a match.",
            "Okay that's fine, mm, morning is the busy one anyway.",
            "Dev could you take the afternoon, or is that, uh, is that too much with the van.",
            "I could, yeah, if someone else drives the van back, I don't like parking it at night.",
            "Hm. Okay. Who else has a licence for the van, does anyone know.",
            "Bea does I think, Bea are you still on the call.",
            "Yeah sorry, I'm here, I was on mute, um, yes I can drive it back.",
            "Oh great, thank you, that, that sorts the afternoon then.",
            "Mm, wait, the, the cold store, did you get the key back from the church.",
            "Not yet, uh, Marisol you said the vicar had it.",
            "He did, I'll, I'll pop round tomorrow, he's always in in the morning.",
            "Okay, lovely. Um, the other thing, the school drive, how did that go, Dev.",
            "Really well actually, like, way more tins than last year, we filled the van twice.",
            "Wow, okay, that's, yeah, that's brilliant, mm.",
            "The only thing, um, a lot of it is close to the date, so we need to, you know, move it quickly.",
            "Right, so could you, uh, could you put the near ones at the front of the shelves this week.",
            "Yeah, yeah, I'll do it on Thursday when I'm in.",
            "Okay. Bea do you think we need more bags, or, uh, are we okay for a month.",
            "We're okay for maybe two weeks, I'll ask the supermarket again, they gave us loads last time.",
            "Mm, okay, thanks. Um, anything else from anyone.",
            "Just, uh, thank you for doing the rota, honestly it's so much easier when you send it round.",
            "Aw, thanks. Okay, um, I'll update it tonight and, yeah, see you all Saturday.",
        ], duration: 24 * 60)
    }

    /// Speech recognition merges a meeting's voices and writes its turns
    /// unevenly: people addressed by name, asked things ("can you", "do you
    /// think") all through it, and meeting words still read as a meeting.
    @Test func aLongMeetingHeardAsOneUnevenVoiceIsAMeeting() {
        for (name, meeting) in [("release", Self.oneVoiceReleaseMeeting), ("rota", Self.oneVoiceRotaCall)] {
            let duration = meeting.map(\.end).max()! - meeting.map(\.start).min()!
            // The back-and-forth cues alone miss it, as on real meeting speech.
            #expect(!RecordingKindDetector.isConversation(meeting, duration: duration), "\(name)")
            #expect(RecordingKindDetector.detect(meeting)
                == RecordingKindDetection(kind: .meeting, reason: "Several people heard"), "\(name)")
        }
    }

    /// Who is spoken to, in how many turns: a name before a request or
    /// question to them ("can you", "you said", "how many"), after "thanks"
    /// or "hi", or closing a question after a comma. Words that open a
    /// sentence ("Okay", "As", "Once") are not names, and a name only
    /// mentioned ("I'm your host, Ben.") is not someone addressed.
    @Test func peopleAddressedByNameAreCounted() {
        let lines = ["Tomas, can you give us the status.", "Tomas you said Friday.",
                     "Ifeoma did you get the logs.", "Thanks Ifeoma.",
                     "Can you send it, Rhea?", "Rhea how many are left.",
                     "Kenji, could you check.",
                     "Okay you said Friday.", "So how many are left.", "As you can see, it doubled.",
                     "Once you have the numbers, it is easy.", "I'm your host, Ben.", "Thanks, Ben.",
                     "Darwin wrote about finches.", "Imagine you are on the island."]
        let segments = Self.transcript(lines, speakers: [SpeakerInfo.othersID], duration: 15 * 60)
        #expect(RecordingKindDetector.addressedPeople(segments)
            == ["Ben": 1, "Ifeoma": 2, "Kenji": 1, "Rhea": 2, "Tomas": 2])
        // A surname after a title is the same person; an interjection is no one.
        let host = Self.transcript(["Dr. Patel, how did you start.", "Interesting, can you say more.",
                                    "Fascinating, how did you do it.", "Hm, did you ever stop."],
                                   speakers: [SpeakerInfo.othersID], duration: 4 * 60)
        #expect(RecordingKindDetector.addressedPeople(host).isEmpty)
    }

    /// A 20-minute talk that speaks to its audience all through ("As you can
    /// see", "Did you know", "How do you measure that?") is still a talk.
    @Test func aTalkThatSpeaksToItsAudienceIsATalk() {
        let lines = [
            "Thanks for having me, um, tonight is about how a small shop survived its worst year.",
            "Did you know most small shops close within five years, uh, most of them in the second.",
            "As you can see from this chart, sales halved in the spring.",
            "How do you measure something like trust, though, that was the real question.",
            "Once you have the numbers, the story, you know, writes itself.",
            "They started a newsletter, nothing fancy, just what came in that week.",
            "Are you still with me, okay, because this next bit is the surprising part.",
            "The newsletter brought back customers who had stopped coming years before.",
            "What do you think happened to the sales in the autumn.",
            "They came back, not all the way, but enough to keep the lights on.",
            "Do you know what the owner said when I asked her why it worked.",
            "She said people like to know who they are buying from, and, mm, that's it.",
            "So if you run a small shop, write to your customers, it costs almost nothing.",
            "That's the whole story, thank you.",
        ]
        let talk = Self.spokenAtLength(lines, duration: 20 * 60)
        #expect(RecordingKindDetector.detect(talk).kind == .talk)
    }

    /// A long podcast interview the speaker pass merged into one voice: the
    /// host asks the guest things all through and uses her name, but one
    /// person questioned is an interview, not a meeting.
    @Test func aPodcastInterviewIsNotAMeeting() {
        var lines = ["Hi and welcome back, I'm your host, Ben.",
                     "My guest today is Dr. Patel, who runs a bakery that, uh, only opens at night.",
                     "Thank you, Ben, it's lovely to be here."]
        let questions = ["Maya, how did you get started.", "And did you always want to bake, or.",
                         "You mentioned the ovens, could you tell us about them.",
                         "Dr. Patel, how did you find staff for night shifts.",
                         "Did you get any help from the council.", "Interesting, can you say more about that.",
                         "Fascinating, how did you price the first loaves.", "So what's next for the bakery."]
        for question in questions + questions + questions + questions {
            lines += [question,
                      "Um, honestly, it started because I couldn't sleep, and the ovens were free at night.",
                      "And people, you know, people coming off late shifts had nowhere to go, so they came to us."]
        }
        lines += ["Thanks so much for coming on, Maya, this has been great.", "Thank you, Ben."]
        let interview = Self.spokenAtLength(lines, duration: 45 * 60)
        #expect(RecordingKindDetector.detect(interview).kind != .meeting)
    }

    /// A talk that thanks its host by name at the start, uses everyday
    /// phrases that sound like meeting words ("stand up for", "an agenda"),
    /// and takes questions by name at the end is still a talk.
    @Test func aTalkWithNamesAtItsEdgesIsATalk() {
        let body = ["Thanks Sarah for having me, tonight is about how to stand up for your ideas at work.",
                    "Everyone in the room has an agenda, and, um, that's fine, that's normal.",
                    "It doesn't need a big speech, it'll only take minutes."]
            + Array(repeating: "The trick is to say the idea early, uh, before the room has decided.", count: 20)
        let questions = ["Okay, I think we have time for questions. Yes, Daniel?",
                         "Could you say more about saying it early?",
                         "Sure, the first five minutes are when people still listen.",
                         "Thanks Priya, you had one.",
                         "Did you ever get it wrong?",
                         "Plenty of times. Thank you all for coming."]
        let talk = Self.transcript(body, speakers: [SpeakerInfo.othersID], duration: 30 * 60)
            + Self.transcript(questions, speakers: [SpeakerInfo.othersID], duration: 6 * 60).map {
                TranscriptSegment(track: $0.track, start: $0.start + 30 * 60, end: $0.end + 30 * 60,
                                  speakerID: $0.speakerID, text: $0.text, isFinal: true)
            }
        #expect(RecordingKindDetector.detect(talk).kind == .talk)
    }

    /// Lectures say "deadline" and "recap" too: with students called on by
    /// name it is still a lecture.
    @Test func aLectureWithADeadlineAndARecapIsALecture() {
        var lines = ["Let's recap last class before we start."]
        for (index, name) in ["Maria", "Sam", "Joel", "Aisha"].enumerated() {
            lines += ["In this course we keep coming back to the equation for, um, momentum, part \(index + 1).",
                      "\(name), can you tell me what happens when the mass doubles.",
                      "It doubles too, yeah, good, and that will be on the exam.",
                      "Do you have any questions so far.",
                      "So, uh, the homework is the problems at the end of the chapter, by Friday."]
        }
        lines.append("The deadline for the problem set is Friday, and the next step is the lab.")
        let lecture = Self.transcript(lines, speakers: [SpeakerInfo.othersID], duration: 40 * 60)
        #expect(RecordingKindDetector.detect(lecture).kind == .lecture)
    }

    /// A long talk that names many people, says "you" to the audience, and
    /// takes questions by name only at the end is still a talk.
    @Test func aLongTalkNamingPeopleIsATalk() {
        let body = [
            "Tonight I want to tell you how the first vaccine was, um, actually tested.",
            "Jenner had heard that milkmaids who caught cowpox didn't get smallpox.",
            "Now you might think that was common knowledge, and in a way it was.",
            "But nobody had, uh, tested it on purpose, and that's the step that matters.",
            "In 1796 he took material from a cowpox sore on a milkmaid's hand.",
            "He scratched it into the arm of a boy, the gardener's son.",
            "Have you ever wondered how anyone agreed to that, I certainly have.",
            "Weeks later Jenner exposed the boy to smallpox, and, mm, nothing happened.",
            "Pasteur picked the idea up almost a century later and gave it the name we use.",
            "He worked with weakened germs, chicken cholera first, then rabies.",
            "What do you think people made of a man injecting a disease on purpose.",
            "They were, um, horrified, and some of them were right to be cautious.",
            "The early methods were dangerous, and, you know, some patients died.",
            "It took careful trials, and many more names than I can mention, to make it safe.",
            "So when you roll up your sleeve, that's two centuries of slow, careful work.",
        ] + Array(repeating: "Each step built on someone else's notebooks, and, uh, their mistakes.", count: 10)
        let questions = [
            "Okay, um, I think we have time for questions. Yes, Daniel?",
            "Did Jenner know why it worked?",
            "No, nobody knew about the immune system then, he just saw that it did.",
            "Thanks Priya, you had one.",
            "Can you say more about the boy, what happened to him?",
            "He lived a long life, as far as we know. Thank you all for coming.",
        ]
        let talk = Self.transcript(body, speakers: [SpeakerInfo.othersID], duration: 30 * 60)
            + Self.transcript(questions, speakers: [SpeakerInfo.othersID], duration: 6 * 60).map {
                TranscriptSegment(track: $0.track, start: $0.start + 30 * 60, end: $0.end + 30 * 60,
                                  speakerID: $0.speakerID, text: $0.text, isFinal: true)
            }
        #expect(RecordingKindDetector.detect(talk).kind == .talk)
    }

    /// A lecturer who calls on students by name and checks they follow,
    /// all through a class, is still lecturing.
    @Test func aLecturerCallingOnStudentsIsALecture() {
        var lines: [String] = []
        let names = ["Maria", "Sam", "Joel", "Aisha"]
        for (index, name) in names.enumerated() {
            lines += ["In this course we keep coming back to the equation for, um, momentum, part \(index + 1).",
                      "\(name), can you tell me what happens when the mass doubles.",
                      "It doubles too, yeah, good, and that will be on the exam.",
                      "Can you all see the board at the back, okay.",
                      "So, uh, the homework is the problems at the end of the chapter, by Friday."]
        }
        let lecture = Self.transcript(lines, speakers: [SpeakerInfo.othersID], duration: 40 * 60)
        #expect(RecordingKindDetector.detect(lecture).kind == .lecture)
    }

    /// "For example", "assignment" and "definition" are everyday words: on
    /// their own they do not make a talk a lecture.
    @Test func everydayTeachingWordsAloneDoNotMakeALecture() {
        let talk = Self.transcript([
            "Tonight I want to talk about how small teams pick what to build next.",
            "For example, one team I worked with kept a single list for everything.",
            "The first assignment for a new person was to read that list.",
            "By definition a list like that grows faster than anyone can read it.",
            "So they started deleting anything older than three months.",
            "Nothing important was lost, and the list became useful again.",
        ], speakers: [SpeakerInfo.othersID], duration: 20 * 60)
        #expect(RecordingKindDetector.detect(talk).kind == .talk)
    }

    @Test func aVoiceWithATinyShareIsNotASpeaker() {
        // One cough attributed to a second voice in an 18-minute talk.
        var segments = Self.talk
        segments.append(TranscriptSegment(track: .file, start: 600, end: 601, speakerID: "speaker-9",
                                          text: "Sorry.", isFinal: true))
        #expect(RecordingKindDetector.detect(segments).kind == .talk)
    }

    @Test func nothingSaidReadsAsAMemo() {
        #expect(RecordingKindDetector.detect([]).kind == .memo)
    }

    // MARK: Parsing per kind

    @Test func eachKindParsesItsShapeOnly() {
        let meeting = #"{"whatHappened": "The team moved the launch.", "decisions": ["Launch on 17 Feb.", "launch on 17 feb."], "actionItems": [{"text": "Fix the pricing page", "owner": "Sam", "due": "before beta"}, {"text": "Hold the press list", "owner": null, "due": null}]}"#
        let parsedMeeting = MeetingSummarizer.parse(meeting, as: .meeting)
        #expect(parsedMeeting?.overview == "The team moved the launch.")
        #expect(parsedMeeting?.decisions == ["Launch on 17 Feb."])
        #expect(parsedMeeting?.actionItems == [MeetingActionItem(text: "Fix the pricing page", owner: "Sam", due: "before beta"),
                                               MeetingActionItem(text: "Hold the press list")])

        let talk = #"{"overview": "Sleep decides what we keep.", "keyIdeas": ["Deep sleep replays."], "takeaway": "Study earlier.", "quotes": [{"text": "\"Sleep isn't the absence of learning.\"", "at": "03:12"}, {"text": "Later.", "at": "1:02:05"}]}"#
        let parsedTalk = MeetingSummarizer.parse(talk, as: .talk)
        #expect(parsedTalk?.kind == .talk)
        #expect(parsedTalk?.quotes == [MeetingQuote(text: "Sleep isn't the absence of learning.", time: 192),
                                       MeetingQuote(text: "Later.", time: 3_725)])
        #expect(parsedTalk?.actionItems.isEmpty == true)
        #expect(MeetingSummarizer.parse(talk, as: .lecture)?.kind == .lecture)

        let memo = #"{"summary": ["Errands for the weekend."], "todos": [{"text": "Buy dog food", "due": null}]}"#
        #expect(MeetingSummarizer.parse(memo, as: .memo)?.actionItems == [MeetingActionItem(text: "Buy dog food")])
        #expect(MeetingSummarizer.parse("```json\n" + memo + "\n```", as: .memo) != nil)

        // Each shape is refused as another kind.
        #expect(MeetingSummarizer.parse(meeting, as: .talk) == nil)
        #expect(MeetingSummarizer.parse(talk, as: .meeting) == nil)
        #expect(MeetingSummarizer.parse(memo, as: .meeting) == nil)
    }

    /// A small model writes "null" or "None" as text where it means no
    /// value: no "due null" row, no owner called "N/A".
    @Test func placeholderOwnersAndDatesMeanNone() throws {
        for placeholder in ["null", "NULL", "None", "none", "N/A", "n/a", "unknown", "Not specified", "TBD", "-", "\u{2014}"] {
            let memo = #"{"summary": ["a"], "todos": [{"text": "Call the bank", "due": "\#(placeholder)"}]}"#
            #expect(MeetingSummarizer.parse(memo, as: .memo)?.actionItems == [MeetingActionItem(text: "Call the bank")],
                    "\(placeholder)")
            let meeting = #"{"whatHappened": "x", "decisions": [], "actionItems": [{"text": "Send it", "owner": "\#(placeholder)", "due": "\#(placeholder)"}]}"#
            let items = try #require(MeetingSummarizer.parse(meeting, as: .meeting)?.actionItems, "\(placeholder)")
            #expect(items == [MeetingActionItem(text: "Send it")], "\(placeholder)")
            #expect(MeetingBlocks.rowText(items[0]) == "Send it")
        }
        // Real values stay, including ones that only start like a placeholder.
        let kept = #"{"whatHappened": "x", "decisions": [], "actionItems": [{"text": "Send it", "owner": "Nonna", "due": "next Tuesday"}]}"#
        #expect(MeetingSummarizer.parse(kept, as: .meeting)?.actionItems
                == [MeetingActionItem(text: "Send it", owner: "Nonna", due: "next Tuesday")])
    }

    // MARK: What happened vs Decisions

    func meetingAnswer(whatHappened: String, decisions: [String]) -> String {
        let data = try! JSONSerialization.data(withJSONObject: ["whatHappened": whatHappened, "decisions": decisions,
                                                                "actionItems": [Any]()])
        return String(decoding: data, as: UTF8.self)
    }

    /// "What happened" says what was discussed; a sentence that only says a
    /// decision again goes, the rest stays.
    @Test func whatHappenedDropsASentenceThatRestatesADecision() {
        let answer = meetingAnswer(
            whatHappened: "The team went through the beta feedback. They decided to ship the beta to the testers.",
            decisions: ["Ship the beta to the testers."])
        #expect(MeetingSummarizer.parse(answer, as: .meeting)?.overview == "The team went through the beta feedback.")
    }

    /// A sentence that adds a number, a name or a date the decision lacks
    /// is not a restatement: it stays.
    @Test func whatHappenedKeepsASentenceWithDetailsTheDecisionLacks() {
        let decision = ["Ship the beta to the testers."]
        for detail in ["They decided to ship the beta to 40 testers.",
                       "They decided Amara will ship the beta to the testers.",
                       "Amara will ship the beta to the testers.",
                       "You will ship the beta to the testers.",
                       "They decided to ship the beta to the testers on Friday.",
                       "They decided to ship the beta to the testers on 14 March."] {
            let whatHappened = "The team went through the beta feedback. " + detail
            #expect(MeetingSummarizer.parse(meetingAnswer(whatHappened: whatHappened, decisions: decision),
                                            as: .meeting)?.overview == whatHappened, "\(detail)")
        }
    }

    /// A sentence that doubts, questions or reverses a decision says more
    /// than the decision: it stays.
    @Test func whatHappenedKeepsASentenceThatDiscussesADecision() {
        let cases: [(String, String)] = [
            ("They questioned the new vendor for printing.", "Use the new vendor for printing."),
            ("They debated whether to ship the beta to the testers.", "Ship the beta to the testers."),
            ("They decided not to ship the beta to the testers.", "Ship the beta to the testers."),
        ]
        for (sentence, decision) in cases {
            let whatHappened = "The team went through the beta feedback. " + sentence
            #expect(MeetingSummarizer.parse(meetingAnswer(whatHappened: whatHappened, decisions: [decision]),
                                            as: .meeting)?.overview == whatHappened, "\(sentence)")
        }
        // Saying who decided adds nothing.
        let restated = meetingAnswer(
            whatHappened: "They went through the beta feedback. The team decided to ship the beta to the testers.",
            decisions: ["Ship the beta to the testers."])
        #expect(MeetingSummarizer.parse(restated, as: .meeting)?.overview == "They went through the beta feedback.")
    }

    /// A paragraph that is only the decisions again stays whole: an empty
    /// "What happened" would lose the summary's first heading.
    @Test func whatHappenedThatOnlyRestatesStaysWhole() {
        let whatHappened = "They decided to ship the beta to the testers."
        let answer = meetingAnswer(whatHappened: whatHappened, decisions: ["Ship the beta to the testers."])
        #expect(MeetingSummarizer.parse(answer, as: .meeting)?.overview == whatHappened)
        // No decisions: nothing to compare with.
        let alone = meetingAnswer(whatHappened: "They met. They talked about the beta.", decisions: [])
        #expect(MeetingSummarizer.parse(alone, as: .meeting)?.overview == "They met. They talked about the beta.")
    }

    @Test func malformedAnswersAreRefused() {
        let rejected: [(String, RecordingKind)] = [
            ("not json", .talk),
            (#"{"overview": "x", "keyIdeas": ["a"], "takeaway": "t", "quotes": [{"text": "q", "at": "3 min"}]}"#, .talk),
            (#"{"overview": "x", "keyIdeas": ["a"], "takeaway": "t", "quotes": [{"text": "q", "at": "03:75"}]}"#, .talk),
            (#"{"overview": "", "keyIdeas": ["a"], "takeaway": "", "quotes": []}"#, .talk),
            (#"{"overview": "x", "keyIdeas": [], "takeaway": "", "quotes": []}"#, .talk),
            (#"{"overview": "x", "keyIdeas": ["a"], "takeaway": "", "quotes": [], "actionItems": []}"#, .talk),
            (#"{"overview": "x", "keyIdeas": ["a"], "quotes": []}"#, .lecture),
            (#"{"whatHappened": "x", "decisions": [], "actionItems": [{"text": "t", "owner": 3}]}"#, .meeting),
            (#"{"whatHappened": "x", "decisions": [], "actionItems": [{"text": "t", "due": ["Friday"]}]}"#, .meeting),
            (#"{"whatHappened": "x", "decisions": [], "actionItems": [{"text": "t", "assignee": "Sam"}]}"#, .meeting),
            (#"{"summary": ["a"], "decisions": [], "actionItems": []}"#, .meeting),
            (#"{"summary": [], "todos": []}"#, .memo),
            (#"{"summary": ["a","b","c","d","e"], "todos": []}"#, .memo),
            (#"{"summary": ["a"], "todos": [{"text": "t", "owner": "Sam"}]}"#, .memo),
            ("Here you go: {\"summary\": [\"a\"], \"todos\": []}", .memo),
        ]
        for (answer, kind) in rejected { #expect(MeetingSummarizer.parse(answer, as: kind) == nil, "\(kind): \(answer)") }
    }

    @Test func quotesAreKeptOnlyWhenTheTranscriptHoldsThem() {
        let segments = Self.talk
        let sections = MeetingSections(kind: .talk, overview: "o", keyIdeas: ["k"], quotes: [
            MeetingQuote(text: "Sleep isn't the absence of learning. It's the second half of it.", time: 0),
            MeetingQuote(text: "Memory is a muscle you train every night.", time: 300),
            MeetingQuote(text: "you can't bank sleep, but you can protect the part that matters", time: 900),
            MeetingQuote(text: "Sleep.", time: 10),
        ])
        let anchored = MeetingSummarizer.anchoringQuotes(sections, in: segments)
        #expect(anchored.quotes.map(\.segmentID) == [segments[2].id, segments[8].id])
        #expect(anchored.quotes.map(\.time) == [segments[2].start, segments[8].start])
    }

    @Test func thePromptResourceHasEveryKind() throws {
        let prompt = try MeetingSummaryPrompt.load()
        #expect(prompt.version == 2 && MeetingSummaryPrompt.currentVersion == 2)
        let meeting = prompt.prompts(for: .meeting)
        #expect(meeting.system.contains("\"whatHappened\"") && meeting.system.contains("\"due\""))
        #expect(meeting.system.contains("Do not repeat the decisions"))
        // Not even in other words, in every step of a long meeting too.
        for text in [meeting.system, meeting.mapSystem, meeting.reduceSystem] {
            #expect(text.contains("not even in other words"))
        }
        // A lecture's notes assume no particular audience.
        let lecture = prompt.prompts(for: .lecture)
        for text in [lecture.system, lecture.mapSystem, lecture.reduceSystem] {
            #expect(!text.lowercased().contains("student"))
        }
        for kind in [RecordingKind.talk, .lecture] {
            let prompts = prompt.prompts(for: kind)
            for text in [prompts.system, prompts.mapSystem, prompts.reduceSystem] {
                #expect(text.contains("\"keyIdeas\"") && text.contains("\"quotes\"") && !text.contains("actionItems"))
            }
            #expect(prompts.system.contains("do not list tasks"))
        }
        #expect(prompt.prompts(for: .memo).system.contains("\"todos\""))
        #expect(prompt.prompts(for: .talk).maximumCompletionTokens > meeting.maximumCompletionTokens)
        #expect(prompt.prompts(for: .memo).maximumCompletionTokens < meeting.maximumCompletionTokens)
        // A resource missing a kind is refused.
        let url = try #require(MeetingResources.bundle.url(forResource: "meeting-summary.v2", withExtension: "json"))
        var root = try #require(try JSONSerialization.jsonObject(with: Data(contentsOf: url)) as? [String: Any])
        var kinds = try #require(root["kinds"] as? [String: Any])
        kinds["memo"] = nil
        root["kinds"] = kinds
        #expect(throws: (any Error).self) { try MeetingSummaryPrompt.parse(JSONSerialization.data(withJSONObject: root)) }
    }

    // MARK: Summarizing as a kind

    static let talkAnswer = #"{"overview": "Sleep is when the brain decides what to keep.", "keyIdeas": ["Deep sleep replays the day.", "REM links new memories to old ones."], "takeaway": "Study earlier and protect the second half of the night.", "quotes": [{"text": "Sleep isn't the absence of learning. It's the second half of it.", "at": "03:30"}]}"#

    @Test func aTalkIsAskedWithTheTalkPromptAndAnchored() async throws {
        let engine = ScriptedEngineService(replies: [.init(content: Self.talkAnswer)])
        let prompt = try MeetingSummaryPrompt.load()
        let summarizer = MeetingSummarizer(engine: engine, prompt: prompt)
        let segments = Self.talk
        let sections = try await summarizer.summarize(segments: segments, speakers: [], kind: .talk)
        #expect(sections.kind == .talk)
        #expect(sections.quotes.first?.segmentID == segments[2].id)
        let request = try #require(engine.requests.first)
        #expect(request.turns.first?.content?.hasPrefix(prompt.prompts(for: .talk).system) == true)
        #expect(request.options.maximumCompletionTokens == prompt.prompts(for: .talk).maximumCompletionTokens)
        #expect(request.options.thinking == false)
    }

    @Test func aLongTalkIsMappedAndReducedInTheTalkShape() async throws {
        let part = #"{"overview": "Part.", "keyIdeas": ["An idea."], "takeaway": "", "quotes": []}"#
        let engine = ScriptedEngineService(replies: Array(repeating: .init(content: part), count: 20),
                                           fallback: .init(content: Self.talkAnswer))
        let prompt = try MeetingSummaryPrompt.load()
        let summarizer = MeetingSummarizer(engine: engine, prompt: prompt, chunkCharacters: 300)
        let segments = Self.talk
        let sections = try await summarizer.summarize(segments: segments, speakers: [], kind: .talk)
        let talk = prompt.prompts(for: .talk)
        let systems = engine.requests.compactMap { $0.turns.first?.content }
        let maps = systems.filter { $0.hasPrefix(talk.mapSystem) }.count
        #expect(maps > 1)
        #expect(systems.allSatisfy { $0.hasPrefix(talk.mapSystem) || $0.hasPrefix(talk.reduceSystem) })
        // The reduce step reads the parts in the talk shape.
        let reduceInput = try #require(engine.requests.last?.turns.last?.content)
        #expect(reduceInput.contains("\"keyIdeas\"") && !reduceInput.contains("actionItems"))
        #expect(sections.kind == .talk)
    }

    // MARK: The switcher

    @MainActor struct Harness {
        let container: ModelContainer
        let writer: InMemoryMeetingNoteWriter
        let summaries: MeetingSummaries
        let engine: ScriptedEngineService
        var context: ModelContext { container.mainContext }

        func record(_ id: UUID) -> NoteRecording? {
            try? context.fetch(FetchDescriptor<Note>(predicate: #Predicate { $0.id == id })).first?.recording
        }
    }

    static let meetingAnswer = #"{"whatHappened": "They talked.", "decisions": [], "actionItems": [{"text": "Send the menu", "owner": "Speaker 1", "due": "Friday"}]}"#

    func harness(replies: [ScriptedEngineService.Reply]) throws -> Harness {
        let container = try AppModelContainer.inMemory()
        let writer = InMemoryMeetingNoteWriter(context: container.mainContext)
        let engine = ScriptedEngineService(replies: replies, fallback: .init(content: Self.meetingAnswer))
        let summaries = MeetingSummaries(engine: engine,
                                         summarizer: MeetingSummarizer(engine: engine, prompt: try MeetingSummaryPrompt.load()),
                                         assistant: nil, writer: writer, todos: nil)
        return Harness(container: container, writer: writer, summaries: summaries, engine: engine)
    }

    func fileNote(_ h: Harness, segments: [TranscriptSegment]) throws -> UUID {
        let id = UUID()
        try h.writer.createNote(id: id, kind: .file, title: "explainer.m4a", createdAt: Self.start)
        let record = NoteRecording(startedAt: Self.start, sourceFileName: "explainer.m4a")
        record.segments = segments
        record.speakers = RecordingSpeakers.fileNames([.others]) // as FileTranscriptionQueue stores them
        record.transcriptionState = .done
        record.endedAt = Self.start
        h.context.insert(record)
        try h.context.fetch(FetchDescriptor<Note>(predicate: #Predicate { $0.id == id })).first?.recording = record
        try h.context.save()
        return id
    }

    /// A note summarized before kinds (both kinds nil) keeps its summary and
    /// is not detected until someone writes it again.
    @Test func aSummaryWrittenBeforeKindsIsKeptAndNotDetected() async throws {
        let h = try harness(replies: [.init(content: Self.talkAnswer)])
        let id = try fileNote(h, segments: Self.talk)
        let old = MeetingSections(summary: ["An older summary."], actionItems: [MeetingActionItem(text: "Read the paper")])
        try h.writer.replaceMeetingSections(old, in: id)
        h.record(id)?.summaryState = .written
        try h.context.save()
        #expect(h.summaries.resumePending().isEmpty)
        h.summaries.summarize(id)
        await h.summaries.waitUntilIdle()
        #expect(h.summaries.detection(for: id) == nil)
        #expect(h.summaries.kind(for: id) == .meeting)
        #expect(h.record(id)?.detectedKind == nil && h.record(id)?.chosenKind == nil)
        #expect(h.writer.body(of: id).sections == old)
        #expect(h.engine.requests.isEmpty)
        // Re-summarizing it detects and writes the new shape.
        h.summaries.requestRedo(id)
        h.summaries.confirmRedo()
        await h.summaries.waitUntilIdle()
        #expect(h.record(id)?.detectedKind == .talk)
        #expect(h.writer.body(of: id).sections?.kind == .talk)
    }

    @Test func theDetectedKindIsUsedAndStored() async throws {
        let h = try harness(replies: [.init(content: Self.talkAnswer)])
        let id = try fileNote(h, segments: Self.talk)
        // Not detected until a summary is written.
        #expect(h.summaries.detection(for: id) == nil)
        h.summaries.summarize(id)
        await h.summaries.waitUntilIdle()
        #expect(h.summaries.status(for: id) == .written)
        #expect(h.summaries.detection(for: id)?.kind == .talk)
        #expect(h.summaries.kind(for: id) == .talk)
        #expect(h.record(id)?.detectedKind == .talk)
        #expect(h.record(id)?.chosenKind == nil)
        #expect(h.writer.body(of: id).sections?.kind == .talk)
        #expect(h.writer.actionItems(in: id).isEmpty)
    }

    @Test func switchingKindsRewritesAndThePickPersists() async throws {
        let h = try harness(replies: [.init(content: Self.talkAnswer), .init(content: Self.meetingAnswer),
                                      .init(content: Self.talkAnswer)])
        let segments = Self.talk + [
            TranscriptSegment(track: .file, start: 1_080, end: 1_083, speakerID: SpeakerInfo.othersID,
                              text: "I'll send the menu Friday.", isFinal: true),
        ]
        let id = try fileNote(h, segments: segments)
        h.summaries.summarize(id)
        await h.summaries.waitUntilIdle()

        h.summaries.setKind(.meeting, for: id)
        await h.summaries.waitUntilIdle()
        #expect(h.summaries.kind(for: id) == .meeting)
        #expect(h.writer.body(of: id).sections?.kind == .meeting)
        #expect(h.writer.actionItems(in: id).map(\.item.due) == ["Friday"])
        let meetingSystem = try MeetingSummaryPrompt.load().prompts(for: .meeting).system
        #expect(h.engine.requests.last?.turns.first?.content?.hasPrefix(meetingSystem) == true)

        // A fresh read of the store keeps the pick.
        let reread = try ModelContext(h.container).fetch(FetchDescriptor<NoteRecording>())
        #expect(reread.first?.chosenKind == .meeting)
        #expect(reread.first?.detectedKind == .talk)

        // Picking the detected kind again follows detection.
        h.summaries.setKind(.talk, for: id)
        await h.summaries.waitUntilIdle()
        #expect(h.record(id)?.chosenKind == nil)
        #expect(h.writer.body(of: id).sections?.kind == .talk)
        #expect(h.engine.requests.count == 3)
    }

    /// Waits (bounded) until the note's summary is being written.
    func waitUntilWriting(_ h: Harness, _ id: UUID) async throws {
        for _ in 0..<500 {
            if case .writing = h.summaries.status(for: id) { return }
            try await Task.sleep(for: .milliseconds(2))
        }
        Issue.record("the summary never started writing")
    }

    @Test func switchingWhileWritingRewritesAfterwards() async throws {
        let prompt = try MeetingSummaryPrompt.load()
        let h = try harness(replies: [.init(content: Self.talkAnswer, delay: .milliseconds(25)),
                                      .init(content: Self.meetingAnswer)])
        let id = try fileNote(h, segments: Self.talk)
        h.summaries.summarize(id)
        try await waitUntilWriting(h, id)
        h.summaries.setKind(.meeting, for: id)
        await h.summaries.waitUntilIdle()
        // The talk was written first, then the meeting after it.
        let systems = h.engine.requests.map { $0.turns.first?.content ?? "" }
        #expect(systems.count == 2)
        #expect(systems.first?.hasPrefix(prompt.prompts(for: .talk).system) == true)
        #expect(systems.last?.hasPrefix(prompt.prompts(for: .meeting).system) == true)
        #expect(h.writer.body(of: id).sections?.kind == .meeting)
        #expect(h.record(id)?.chosenKind == .meeting)
    }

    @Test func aMicrophoneMeetingIsSummarizedAsAMeeting() async throws {
        let h = try harness(replies: [.init(content: Self.meetingAnswer)])
        let id = UUID()
        try h.writer.createNote(id: id, kind: .meeting, title: "Standup", createdAt: Self.start)
        let record = NoteRecording(startedAt: Self.start)
        record.segments = Self.transcript(Self.talkLines, speakers: [SpeakerInfo.youID], duration: 20 * 60,
                                          track: .microphone)
        record.speakers = [.you]
        record.transcriptionState = .done
        record.endedAt = Self.start
        h.context.insert(record)
        try h.context.fetch(FetchDescriptor<Note>(predicate: #Predicate { $0.id == id })).first?.recording = record
        try h.context.save()
        h.summaries.summarize(id)
        await h.summaries.waitUntilIdle()
        #expect(h.record(id)?.detectedKind == .meeting)
        #expect(h.summaries.detection(for: id)?.reason == "Recorded as a meeting")
        #expect(h.writer.body(of: id).sections?.kind == .meeting)
    }

    /// A rename made while the summary is written reaches that summary.
    @Test func aRenameWhileWritingReachesTheSummary() async throws {
        let h = try harness(replies: [.init(content: Self.meetingAnswer, delay: .milliseconds(25))])
        let id = try fileNote(h, segments: Self.talk)
        h.record(id)?.chosenKind = .meeting
        try h.context.save()
        h.summaries.summarize(id)
        try await waitUntilWriting(h, id)
        let record = try #require(h.record(id))
        record.speakers = record.speakers.map { SpeakerInfo(id: $0.id, name: "Priya", colorIndex: $0.colorIndex) }
        try h.context.save()
        try h.writer.renameSpeaker(from: "Speaker 1", to: "Priya", in: id)
        await h.summaries.waitUntilIdle()
        #expect(h.writer.actionItems(in: id).map(\.item.owner) == ["Priya"])
    }

    /// While Quick writes, the store says writing, not failed: anything that
    /// reads it (a badge, another view) sees no false failure.
    @Test func theStoreSaysWritingWhileQuickWrites() async throws {
        let h = try harness(replies: [.init(content: Self.meetingAnswer, delay: .milliseconds(25))])
        let id = try fileNote(h, segments: Self.talk)
        h.record(id)?.chosenKind = .meeting
        try h.context.save()
        h.summaries.summarize(id)
        try await waitUntilWriting(h, id)
        #expect(h.record(id)?.summaryState == .writing)
        await h.summaries.waitUntilIdle()
        #expect(h.record(id)?.summaryState == .written)
    }

    /// A summary still writing when the app quit shows Retry at launch and
    /// is not started again by itself.
    @Test func aSummaryInterruptedWhileWritingShowsRetry() async throws {
        let h = try harness(replies: [.init(content: Self.meetingAnswer)])
        let id = try fileNote(h, segments: Self.talk)
        h.record(id)?.endedAt = Self.start
        h.record(id)?.summaryState = .writing
        try h.context.save()
        #expect(h.summaries.status(for: id) == .failed(MeetingSummaryError.unreadableAnswer.message))
        #expect(h.summaries.resumePending().isEmpty)
        await h.summaries.waitUntilIdle()
        #expect(h.engine.requests.isEmpty)
    }

    /// A switch that fails, then a switch back that succeeds, writes new
    /// action items: they can be added to To-dos again.
    @Test func aSummaryWrittenAfterAFailedSwitchCanAddItsToDos() async throws {
        let h = try harness(replies: [.init(content: Self.meetingAnswer),
                                      .init(content: "not json"), .init(content: "not json")])
        let id = try fileNote(h, segments: Self.talk)
        h.record(id)?.chosenKind = .meeting
        try h.context.save()
        h.summaries.summarize(id)
        await h.summaries.waitUntilIdle()
        h.record(id)?.todosAddedAt = Self.start
        try h.context.save()
        h.summaries.setKind(.memo, for: id)
        await h.summaries.waitUntilIdle()
        #expect(h.record(id)?.summaryState == .failed)
        h.summaries.setKind(.meeting, for: id)
        await h.summaries.waitUntilIdle()
        #expect(h.record(id)?.summaryState == .written)
        #expect(h.writer.body(of: id).sections?.kind == .meeting)
        #expect(h.record(id)?.todosAddedAt == nil)
        #expect(!h.summaries.todosAdded(for: id))
    }

    // MARK: Switching over the person's changes

    /// A file note with a meeting summary written by Quick.
    func writtenMeeting(_ h: Harness) async throws -> UUID {
        let id = try fileNote(h, segments: Self.talk)
        h.record(id)?.chosenKind = .meeting
        try h.context.save()
        h.summaries.summarize(id)
        await h.summaries.waitUntilIdle()
        #expect(h.writer.body(of: id).sections?.kind == .meeting)
        return id
    }

    @Test(arguments: ["queued", "writing", "switch", "rerun", "undo"])
    func aNewChecklistEditOutlivesTheRewriteItWasNotPartOf(_ stage: String) async throws {
        let h = try harness(replies: [.init(content: Self.meetingAnswer),
                                      .init(content: stage == "switch" ? Self.talkAnswer : Self.meetingAnswer,
                                            delay: .milliseconds(100)),
                                      .init(content: Self.talkAnswer)])
        let id = try await writtenMeeting(h)
        let record = try #require(h.record(id))
        let digest = record.summaryDigestRawValue
        record.todosAddedAt = Self.start
        try h.context.save()
        let undo = stage == "undo"
        if undo { h.writer.setActionItem(at: 0, done: true, in: id) }
        if stage == "switch" {
            h.summaries.setKind(.talk, for: id)
        } else {
            h.summaries.requestRedo(id)
            h.summaries.confirmRedo()
        }
        if stage != "queued" { try await waitUntilWriting(h, id) }
        if stage == "rerun" { h.summaries.setKind(.talk, for: id) }
        h.writer.setActionItem(at: 0, done: !undo, in: id)
        await h.summaries.waitUntilIdle()

        #expect(h.writer.actionItems(in: id).map(\.isDone) == [!undo])
        #expect(record.todosAddedAt == Self.start)
        #expect(record.summaryDigestRawValue == digest)
        #expect(record.summaryState == .written)
        #expect(h.summaries.kind(for: id) == .meeting)
        #expect(h.engine.requests.count == (stage == "queued" ? 1 : 2))
        guard case .failed(let message) = h.summaries.status(for: id) else {
            Issue.record("A discarded rewrite must explain that the edits were kept")
            return
        }
        #expect(message.contains("kept"))
        // Retry goes back through the existing confirmation for this note.
        h.summaries.retry(id)
        if stage == "switch" || stage == "rerun" {
            #expect(h.summaries.switchConfirmation == MeetingSummaries.KindSwitch(noteID: id, kind: .talk))
            h.summaries.cancelSwitch()
        } else {
            #expect(h.summaries.redoConfirmation == id)
            h.summaries.cancelRedo()
        }
        await h.summaries.waitUntilIdle()
        #expect(h.writer.actionItems(in: id).map(\.isDone) == [!undo])
    }

    @Test func aConfirmedEditAndASpeakerRenameStillAllowTheRequestedRewrite() async throws {
        let next = Self.meetingAnswer.replacingOccurrences(of: "Send the menu", with: "Print the notice")
        let h = try harness(replies: [.init(content: Self.meetingAnswer), .init(content: next),
                                      .init(content: Self.meetingAnswer, delay: .milliseconds(100))])
        let id = try await writtenMeeting(h)
        h.writer.setActionItem(at: 0, done: true, in: id)
        h.summaries.requestRedo(id)
        h.summaries.confirmRedo()
        await h.summaries.waitUntilIdle()
        #expect(h.writer.actionItems(in: id).map(\.item.text) == ["Print the notice"])

        let session = MeetingSession(speech: FakeSpeechService(), writer: h.writer)
        let transcript = try #require(session.transcript(for: id))
        h.summaries.requestRedo(id)
        h.summaries.confirmRedo()
        try await waitUntilWriting(h, id)
        h.writer.typedNotes[id] = "My private notes."
        transcript.rename(speakerID: SpeakerInfo.othersID, to: "Dr Lee")
        await h.summaries.waitUntilIdle()
        #expect(h.summaries.status(for: id) == .written)
        #expect(h.writer.actionItems(in: id).map(\.item.text) == ["Send the menu"])
        #expect(h.writer.actionItems(in: id).map(\.item.owner) == ["Dr Lee"])
        #expect(h.writer.personalNotes(in: id) == "My private notes.")
    }

    @Test func aSwitchOverAnUnchangedSummaryRewritesAtOnce() async throws {
        let h = try harness(replies: [.init(content: Self.meetingAnswer), .init(content: Self.talkAnswer)])
        let id = try await writtenMeeting(h)
        #expect(h.record(id)?.summaryDigestRawValue?.count == 64)
        h.summaries.setKind(.talk, for: id)
        #expect(h.summaries.switchConfirmation == nil)
        await h.summaries.waitUntilIdle()
        #expect(h.writer.body(of: id).sections?.kind == .talk)
        #expect(h.engine.requests.count == 2)
    }

    @Test func aSwitchOverAChangedSummaryAsksFirst() async throws {
        let h = try harness(replies: [.init(content: Self.meetingAnswer), .init(content: Self.talkAnswer)])
        let id = try await writtenMeeting(h)
        h.writer.setActionItem(at: 0, done: true, in: id)
        h.summaries.setKind(.talk, for: id)
        #expect(h.summaries.switchConfirmation == MeetingSummaries.KindSwitch(noteID: id, kind: .talk))
        #expect(h.summaries.kind(for: id) == .meeting)
        await h.summaries.waitUntilIdle()
        #expect(h.engine.requests.count == 1)
        h.summaries.confirmSwitch()
        #expect(h.summaries.switchConfirmation == nil)
        await h.summaries.waitUntilIdle()
        #expect(h.writer.body(of: id).sections?.kind == .talk)
        #expect(h.summaries.kind(for: id) == .talk)
        #expect(h.engine.requests.count == 2)
    }

    @Test func cancellingASwitchKeepsTheKindAndTheSummary() async throws {
        let h = try harness(replies: [.init(content: Self.meetingAnswer), .init(content: Self.talkAnswer)])
        let id = try await writtenMeeting(h)
        h.writer.setActionItem(at: 0, done: true, in: id)
        h.summaries.setKind(.talk, for: id)
        h.summaries.cancelSwitch()
        await h.summaries.waitUntilIdle()
        #expect(h.summaries.switchConfirmation == nil)
        #expect(h.summaries.kind(for: id) == .meeting)
        #expect(h.record(id)?.chosenKind == .meeting)
        #expect(h.writer.body(of: id).sections?.kind == .meeting)
        #expect(h.writer.actionItems(in: id).map(\.isDone) == [true])
        #expect(h.engine.requests.count == 1)
    }

    @Test func aSummaryWrittenBeforeDigestsAsksBeforeASwitch() async throws {
        let h = try harness(replies: [.init(content: Self.meetingAnswer)])
        let id = try await writtenMeeting(h)
        h.record(id)?.summaryDigestRawValue = nil
        try h.context.save()
        h.summaries.setKind(.talk, for: id)
        #expect(h.summaries.switchConfirmation?.kind == .talk)
    }

    @Test func theSwitchConfirmNamesTheKind() {
        #expect(MeetingSummaries.switchTitle(for: .talk) == "Rewrite as a Talk?")
        #expect(MeetingSummaries.switchMessage == "Your changes to this summary will be lost.")
    }

    /// The summary text a switch compares: an edit or a tick in the summary
    /// changes it; the person's own notes below don't.
    @Test func theSummaryTextChangesWithEditsAndTicksOnly() throws {
        let sections = MeetingSections(kind: .meeting, overview: "They met.", decisions: ["Ship it."],
                                       actionItems: [MeetingActionItem(text: "Send the menu", owner: "Sam")])
        let blocks = MeetingBlocks.blocks(for: sections) + [.paragraph(runs: [TextRun("My note.")])]
        let text = try #require(MeetingBlocks.summaryText(in: blocks))
        #expect(MeetingBlocks.summaryText(in: MeetingBlocks.blocks(for: sections)) == text)
        #expect(MeetingBlocks.summaryText(in: blocks + [.paragraph(runs: [TextRun("Another.")])]) == text)
        // The same in every launch and build: the text and its SHA-256 are
        // pinned (the digest computed with shasum -a 256 on this text).
        #expect(text == """
            heading 2 [ 0: 13:What happened]
            paragraph [ 0: 9:They met.]
            heading 2 [ 0: 9:Decisions]
            bullet 0 [ 0: 8:Ship it.]
            heading 2 [ 0: 12:Action items]
            check 0 open [ 0: 20:Send the menu \u{00B7} Sam]
            """)
        #expect(MeetingSummaryDigest.of(text) == "887a257c768af8c088f5b1eb54f00390cb94c0d6bcde7dcc12335bd69ea7b530")

        var edited = blocks
        let decision = try #require(edited.firstIndex { $0.text == "Ship it." })
        edited[decision] = .bullet(runs: [TextRun("Ship it on Friday.")], indent: 0)
        #expect(MeetingBlocks.summaryText(in: edited) != text)

        var ticked = blocks
        let row = try #require(ticked.firstIndex { if case .check = $0 { true } else { false } })
        guard case .check(let runs, _, let indent) = ticked[row] else { return }
        ticked[row] = .check(runs: runs, done: true, indent: indent)
        #expect(MeetingBlocks.summaryText(in: ticked) != text)

        var bold = blocks
        bold[decision] = .bullet(runs: [TextRun("Ship it.", bold: true)], indent: 0)
        #expect(MeetingBlocks.summaryText(in: bold) != text)

        #expect(MeetingBlocks.summaryText(in: [.paragraph(runs: [TextRun("Only my note.")])]) == nil)
    }

    /// The summary's end line looks empty: typing on it, or joining it to the
    /// last row with Backspace, is not a change to the summary (the rewrite
    /// keeps the typed line).
    @Test func typingOnTheSummaryEndLineIsNotAChange() throws {
        let sections = MeetingSections(kind: .meeting, overview: "They met.", decisions: ["Ship it."],
                                       actionItems: [MeetingActionItem(text: "Send the menu", owner: "Sam")])
        let blocks = MeetingBlocks.blocks(for: sections)
        let text = try #require(MeetingBlocks.summaryText(in: blocks))
        let end = try #require(blocks.lastIndex(of: MeetingBlocks.endMarker))

        var typed = blocks
        typed[end] = .paragraph(runs: [TextRun(MeetingBlocks.generatedMark + "My idea")])
        #expect(MeetingBlocks.summaryText(in: typed) == text)

        var joined = blocks
        joined.remove(at: end)
        guard case .check(let runs, let done, let indent) = joined[end - 1] else {
            Issue.record("the last summary row is not a checklist row")
            return
        }
        joined[end - 1] = .check(runs: runs + [TextRun(MeetingBlocks.generatedMark)], done: done, indent: indent)
        #expect(MeetingBlocks.summaryText(in: joined) == text)
    }

    // MARK: Blocks per kind

    @Test func aTalkWritesOverviewIdeasTakeawayAndPlayableQuotes() throws {
        let segment = UUID()
        let sections = MeetingSections(kind: .talk, overview: "The point.", keyIdeas: ["One.", "Two."],
                                       takeaway: "Remember this.",
                                       quotes: [MeetingQuote(text: "A line.", time: 192, segmentID: segment)])
        let blocks = MeetingBlocks.blocks(for: sections)
        #expect(blocks.map(\.text) == ["Overview\u{2060}", "The point.", "Key ideas", "One.", "Two.", "Takeaway",
                                       "Remember this.", "Quotes", "\u{201C}A line.\u{201D}", "", "\u{2060}"])
        #expect(blocks[9] == .transcriptAnchor(segmentID: segment))
        #expect(MeetingBlocks.actionItems(in: blocks).isEmpty)
        // Without the end line the range still covers every generated block, and stops at the person's own.
        let typed = Array(blocks.dropLast()) + [.paragraph(runs: [TextRun("Mine.")]), .bullet(runs: [TextRun("Mine too")], indent: 0)]
        #expect(MeetingBlocks.sectionRange(in: typed) == 0..<10)
        #expect(MeetingBlocks.personalNotes(in: typed) == "Mine.\nMine too")
    }

    @Test func aMeetingAndAMemoWriteTheirTasksWithOwnersAndDates() {
        let meeting = MeetingSections(kind: .meeting, overview: "Moved the launch.", decisions: ["Launch on the 17th."],
                                      actionItems: [MeetingActionItem(text: "Fix pricing", owner: "Sam", due: "Friday"),
                                                    MeetingActionItem(text: "Hold press", due: "next week"),
                                                    MeetingActionItem(text: "Book room")])
        let blocks = MeetingBlocks.blocks(for: meeting)
        #expect(blocks.map(\.text) == ["What happened\u{2060}", "Moved the launch.", "Decisions", "Launch on the 17th.",
                                       "Action items", "Fix pricing · Sam · due Friday", "Hold press · due next week",
                                       "Book room", "\u{2060}"])
        #expect(MeetingBlocks.actionItems(in: blocks).map(\.item) == meeting.actionItems)

        let memo = MeetingSections(kind: .memo, summary: ["Errands."], actionItems: [MeetingActionItem(text: "Buy dog food")])
        let memoBlocks = MeetingBlocks.blocks(for: memo)
        #expect(memoBlocks.map(\.text) == ["Summary\u{2060}", "Errands.", "To-dos", "Buy dog food", "\u{2060}"])
        #expect(MeetingBlocks.actionItems(in: memoBlocks).map(\.item) == memo.actionItems)

        // Another kind replaces the range written before.
        let replaced = MeetingBlocks.replacingSections(in: [.heading(level: .title, runs: [TextRun("T")])] + blocks,
                                                       with: memo)
        #expect(replaced.map(\.text) == ["T"] + memoBlocks.map(\.text))
    }

    // MARK: Speakers

    /// File speakers are named once, when the transcript is first stored.
    /// A file note stored by an older build keeps the names its summary and
    /// transcript use: a rename changes that one speaker and nothing else.
    @Test func aRenameInAFileStoredBeforeChangesOnlyThatSpeaker() throws {
        let container = try AppModelContainer.inMemory()
        let record = NoteRecording(startedAt: Self.start, sourceFileName: "call.m4a")
        container.mainContext.insert(record)
        let stored = [SpeakerInfo(id: "s2", name: "Speaker 2", colorIndex: 1),
                      SpeakerInfo(id: "s3", name: "Speaker 3", colorIndex: 2), .others]
        record.speakersJSON = RecordingCoding.encode(stored)
        record.summaryState = .written
        #expect(record.speakers.map(\.name) == ["Speaker 2", "Speaker 3", "Others"])
        // As MeetingSession.saveRenames writes it back.
        var renamed = stored
        renamed[0].name = "Priya"
        record.speakers = renamed
        #expect(record.speakers.map(\.name) == ["Priya", "Speaker 3", "Others"])
        renamed[0].name = "Speaker 2"
        record.speakers = renamed
        #expect(record.speakers.map(\.name) == ["Speaker 2", "Speaker 3", "Others"])
    }

    @Test func aSoloFileShowsOneNamedSpeaker() {
        #expect(RecordingSpeakers.fileNames([.others]).map(\.name) == ["Speaker 1"])
        // Diarized files number from 1, and a voice left unlabelled comes after.
        #expect(RecordingSpeakers.fileNames([SpeakerInfo(id: "speaker-0", name: "Speaker 2", colorIndex: 1),
                                             SpeakerInfo(id: "speaker-1", name: "Speaker 3", colorIndex: 2),
                                             .others]).map(\.name) == ["Speaker 1", "Speaker 2", "Speaker 3"])
        // Names the person gave stay.
        #expect(RecordingSpeakers.fileNames([SpeakerInfo(id: "speaker-0", name: "Priya", colorIndex: 1),
                                             SpeakerInfo(id: "speaker-1", name: "Speaker 3", colorIndex: 2)])
                    .map(\.name) == ["Priya", "Speaker 3"])
    }

    @Test func aRenameReachesTheWrittenSummaryButNotQuotesOrTheirWords() {
        let blocks = [NoteDocument.Block.heading(level: .title, runs: [TextRun("Sync")])]
            + MeetingBlocks.blocks(for: MeetingSections(
                kind: .meeting, overview: "Speaker 1 raised pricing; Speaker 10 agreed.",
                decisions: ["Speaker 1 owns pricing."],
                actionItems: [MeetingActionItem(text: "Fix pricing", owner: "Speaker 1")]))
            + [.paragraph(runs: [TextRun("My note about Speaker 1.")])]
        let renamed = MeetingBlocks.renamingSpeaker(in: blocks, from: "Speaker 1", to: "Sam")
        #expect(renamed.map(\.text) == ["Sync", "What happened\u{2060}", "Sam raised pricing; Speaker 10 agreed.",
                                        "Decisions", "Sam owns pricing.", "Action items", "Fix pricing · Sam",
                                        "\u{2060}", "My note about Speaker 1."])
        let talk = MeetingBlocks.blocks(for: MeetingSections(kind: .talk, overview: "Speaker 1 argues.", keyIdeas: ["x"],
                                                             quotes: [MeetingQuote(text: "Speaker 1 here.", time: 0,
                                                                                   segmentID: UUID())]))
        #expect(MeetingBlocks.renamingSpeaker(in: talk, from: "Speaker 1", to: "Dr Lee").map(\.text).contains("\u{201C}Speaker 1 here.\u{201D}"))
        #expect(MeetingBlocks.renamingSpeaker(in: talk, from: "Speaker 1", to: "Dr Lee").map(\.text).contains("Dr Lee argues."))
    }

    @Test func renamingInAFinishedNoteUpdatesItsSummary() async throws {
        let container = try AppModelContainer.inMemory()
        let notes = NoteStore(container: container, attachments: .temporary(), speech: FakeSpeechService())
        let session = MeetingSession(speech: FakeSpeechService(), writer: notes)
        let id = UUID()
        try notes.createNote(id: id, kind: .file, title: "explainer.m4a", createdAt: Self.start)
        let record = NoteRecording(startedAt: Self.start, sourceFileName: "explainer.m4a")
        record.segments = Self.talk
        record.speakers = RecordingSpeakers.fileNames([.others]) // as FileTranscriptionQueue stores them
        record.transcriptionState = .done
        container.mainContext.insert(record)
        try notes.note(id: id)?.recording = record
        try container.mainContext.save()
        try notes.replaceMeetingSections(MeetingSections(kind: .talk, overview: "Speaker 1 explains sleep.",
                                                         keyIdeas: ["Speaker 1 cites a study."]), in: id)

        let transcript = try #require(session.transcript(for: id))
        #expect(transcript.speaker(for: Self.talk[0]).name == "Speaker 1")
        transcript.rename(speakerID: SpeakerInfo.othersID, to: "Dr Lee")
        let note = try #require(try notes.note(id: id))
        let texts = notes.document(of: note).blocks.map(\.text)
        #expect(texts.contains("Dr Lee explains sleep."))
        #expect(texts.contains("Dr Lee cites a study."))
        #expect(record.speakers.map(\.name) == ["Dr Lee"])
    }

    /// A rename rewrites the summary, but it is not the person's change to
    /// it: an unchanged summary still switches at once afterwards.
    @Test func aRenameKeepsAnUnchangedSummaryUnchanged() async throws {
        let container = try AppModelContainer.inMemory()
        let notes = NoteStore(container: container, attachments: .temporary(), speech: FakeSpeechService())
        let session = MeetingSession(speech: FakeSpeechService(), writer: notes)
        let id = UUID()
        try notes.createNote(id: id, kind: .file, title: "explainer.m4a", createdAt: Self.start)
        let record = NoteRecording(startedAt: Self.start, sourceFileName: "explainer.m4a")
        record.segments = Self.talk
        record.speakers = RecordingSpeakers.fileNames([.others])
        record.transcriptionState = .done
        container.mainContext.insert(record)
        try notes.note(id: id)?.recording = record
        try container.mainContext.save()
        try notes.replaceMeetingSections(MeetingSections(kind: .talk, overview: "Speaker 1 explains sleep.",
                                                         keyIdeas: ["Speaker 1 cites a study."]), in: id)
        record.summaryDigestRawValue = MeetingSummaryDigest.current(in: id, writer: notes)
        let before = record.summaryDigestRawValue

        let transcript = try #require(session.transcript(for: id))
        transcript.rename(speakerID: SpeakerInfo.othersID, to: "Dr Lee")
        #expect(record.summaryDigestRawValue != before)
        #expect(MeetingSummaryDigest.isUnchanged(record, noteID: id, writer: notes))

        // A summary the person changed stays changed after a rename.
        let changed = String(repeating: "0", count: 64)
        record.summaryDigestRawValue = changed
        transcript.rename(speakerID: SpeakerInfo.othersID, to: "Prof Lee")
        #expect(record.summaryDigestRawValue == changed)
        #expect(!MeetingSummaryDigest.isUnchanged(record, noteID: id, writer: notes))
    }

    /// Through the Notes store: Quick writes the summary, the person types
    /// on its end line, and a switch still rewrites at once.
    @Test func aNotesStoreSummarySwitchesAtOnceAfterTypingBelowIt() async throws {
        let container = try AppModelContainer.inMemory()
        let notes = NoteStore(container: container, attachments: .temporary(), speech: FakeSpeechService())
        let engine = ScriptedEngineService(replies: [.init(content: Self.meetingAnswer), .init(content: Self.talkAnswer)],
                                           fallback: .init(content: Self.meetingAnswer))
        let summaries = MeetingSummaries(engine: engine,
                                         summarizer: MeetingSummarizer(engine: engine, prompt: try MeetingSummaryPrompt.load()),
                                         assistant: nil, writer: notes, todos: nil)
        let id = UUID()
        try notes.createNote(id: id, kind: .file, title: "explainer.m4a", createdAt: Self.start)
        let record = NoteRecording(startedAt: Self.start, sourceFileName: "explainer.m4a")
        record.segments = Self.talk
        record.speakers = RecordingSpeakers.fileNames([.others])
        record.transcriptionState = .done
        record.chosenKind = .meeting
        container.mainContext.insert(record)
        try notes.note(id: id)?.recording = record
        try container.mainContext.save()
        summaries.summarize(id)
        await summaries.waitUntilIdle()
        #expect(record.summaryState == .written)

        let note = try #require(try notes.note(id: id))
        var document = notes.document(of: note)
        let end = try #require(document.blocks.lastIndex(of: MeetingBlocks.endMarker))
        document.blocks[end] = .paragraph(runs: [TextRun(MeetingBlocks.generatedMark + "My idea")])
        try notes.save(document, to: note)

        summaries.setKind(.talk, for: id)
        #expect(summaries.switchConfirmation == nil)
        await summaries.waitUntilIdle()
        let texts = notes.document(of: note).blocks.map(\.text)
        #expect(texts.contains("Key ideas"))
        #expect(texts.contains(MeetingBlocks.generatedMark + "My idea"))
    }

    // MARK: Schema

    // MARK: Older JSON and the UI harness

    @Test func sectionsWrittenBeforeKindsStillDecode() throws {
        let json = #"{"summary": ["We met."], "decisions": ["Ship Thursday"], "actionItems": [{"text": "Send screenshots", "owner": "Ana"}]}"#
        let sections = try JSONDecoder().decode(MeetingSections.self, from: Data(json.utf8))
        #expect(sections == MeetingSections(summary: ["We met."], decisions: ["Ship Thursday"],
                                            actionItems: [MeetingActionItem(text: "Send screenshots", owner: "Ana")]))
        let round = try JSONDecoder().decode(MeetingSections.self, from: JSONEncoder().encode(sections))
        #expect(round == sections)
    }

    static let harnessFixture = URL(fileURLWithPath: #filePath)
        .deletingLastPathComponent().deletingLastPathComponent().deletingLastPathComponent()
        .appending(path: "Fixtures/UIHarness/default")

    /// The UI harness's default chat.json answers both fixture recordings in
    /// their detected kind's shape, so Summarise works in the harness.
    @Test func theHarnessSummarisesItsRecordingsInTheirKind() async throws {
        let harness = try AppServices.uiHarness(fixture: UIHarnessFixture.load(from: Self.harnessFixture))
        let services = harness.services
        let notes = try services.notes.context.fetch(FetchDescriptor<Note>()).filter { $0.recording != nil }
        let meeting = try #require(notes.first { $0.kind == .meeting })
        let talk = try #require(notes.first { $0.kind == .file })
        #expect(services.summaries.detection(for: meeting.id) == nil)
        #expect(services.summaries.detection(for: talk.id) == nil)
        services.summaries.summarize(talk.id)
        await services.summaries.waitUntilIdle()
        // The seeded meeting summary is written, so it is redone.
        services.summaries.requestRedo(meeting.id)
        services.summaries.confirmRedo()
        await services.summaries.waitUntilIdle()
        #expect(meeting.recording?.summaryState == .written)
        #expect(talk.recording?.summaryState == .written)
        #expect(services.summaries.detection(for: meeting.id)?.kind == .meeting)
        #expect(services.summaries.detection(for: talk.id)?.kind == .talk)
        let talkText = services.notes.document(of: talk).blocks.map(\.text)
        #expect(talkText.contains("Overview\u{2060}") && talkText.contains("Quotes"))
        #expect(!talkText.contains("Action items"))
        let meetingText = services.notes.document(of: meeting).blocks.map(\.text)
        #expect(meetingText.contains("What happened\u{2060}") && meetingText.contains("Action items"))
    }
}
