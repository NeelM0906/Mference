import Foundation
@testable import MferenceAppCore
@testable import MferenceAppUI
import MferenceDesign
import SwiftUI
import Testing

/// Owner changes 2026-12-10: an answer's actions are small, borderless icons;
/// a new chat opens with its composer in the middle and a short greeting.
@MainActor
@Suite struct QuietActionsAndCenteredChatTests {
    static func date(hour: Int, day: Int = 10) -> Date {
        var parts = DateComponents()
        parts.year = 2026; parts.month = 12; parts.day = day; parts.hour = hour; parts.minute = 5
        return Calendar(identifier: .gregorian).date(from: parts)!
    }

    // MARK: Greeting

    @Test func theGreetingFollowsTheTimeOfDay() {
        let calendar = Calendar(identifier: .gregorian)
        #expect(ChatGreeting.lines(for: .morning).contains(ChatGreeting.line(at: Self.date(hour: 8), calendar: calendar)))
        #expect(ChatGreeting.lines(for: .afternoon).contains(ChatGreeting.line(at: Self.date(hour: 14), calendar: calendar)))
        #expect(ChatGreeting.lines(for: .evening).contains(ChatGreeting.line(at: Self.date(hour: 19), calendar: calendar)))
        #expect(ChatGreeting.lines(for: .late).contains(ChatGreeting.line(at: Self.date(hour: 23), calendar: calendar)))
        #expect(ChatGreeting.lines(for: .late).contains(ChatGreeting.line(at: Self.date(hour: 2), calendar: calendar)))
    }

    /// The same day and time of day give the same line (stable snapshots);
    /// the set is small and every line asks.
    @Test func theGreetingIsStableAndSmall() {
        let calendar = Calendar(identifier: .gregorian)
        #expect(ChatGreeting.line(at: Self.date(hour: 18), calendar: calendar)
                == ChatGreeting.line(at: Self.date(hour: 21), calendar: calendar))
        for bucket in ChatGreeting.Bucket.allCases {
            let lines = ChatGreeting.lines(for: bucket)
            #expect((2...3).contains(lines.count))
            #expect(lines.allSatisfy { $0.hasSuffix("?") })
        }
        let days = Set((1...6).map { ChatGreeting.line(at: Self.date(hour: 19, day: $0), calendar: calendar) })
        #expect(days.count > 1, "the line changes from day to day")
    }

    // MARK: Centered empty chat

    @Test func anEmptyChatCentersItsComposerUntilTheFirstSend() async throws {
        let container = try AppModelContainer.inMemory()
        let service = ScriptedEngineService(fallback: .init(content: "Hi.", chunk: 1, delay: .milliseconds(5)))
        let chat = ChatViewModel(service: service, store: ConversationStore(container: container))
        #expect(ChatEmptyLayout.isCentered(chat))
        chat.draft = "Hello"
        chat.send()
        #expect(!ChatEmptyLayout.isCentered(chat), "docks at the bottom from the first send")
        await chat.waitUntilIdle()
        #expect(!ChatEmptyLayout.isCentered(chat))
        chat.newChat()
        #expect(ChatEmptyLayout.isCentered(chat))
    }

    /// An error with no message yet (a first send that could not be saved)
    /// shows in the list, so the chat docks to show it.
    @Test func anErrorBeforeAnyMessageDocksTheComposer() throws {
        let container = try AppModelContainer.inMemory()
        let chat = ChatViewModel(service: ScriptedEngineService(), store: ConversationStore(container: container))
        chat.errorMessage = "Mference could not save this message."
        #expect(!ChatEmptyLayout.isCentered(chat))
    }

    /// The owner dropped the starter chips (2026-12-10): an empty chat is
    /// one centered group, the greeting right above the composer (with its
    /// metrics row), between two equal spaces; after the first message the
    /// list fills the area and the composer sits at the bottom.
    @Test func anEmptyChatIsOneCenteredGroupWithNoChips() async throws {
        let container = try AppModelContainer.inMemory()
        let service = ScriptedEngineService(fallback: .init(content: "Hi.", chunk: 1, delay: .milliseconds(5)))
        let chat = ChatViewModel(service: service, store: ConversationStore(container: container))
        #expect(ChatEmptyLayout.parts(chat) == [.space, .greeting, .composer, .space])
        chat.draft = "Hello"
        chat.send()
        #expect(ChatEmptyLayout.parts(chat) == [.messages, .composer])
        await chat.waitUntilIdle()
        #expect(ChatEmptyLayout.parts(chat) == [.messages, .composer])
        chat.newChat()
        #expect(ChatEmptyLayout.parts(chat) == [.space, .greeting, .composer, .space])
    }

    /// The model menu hangs upward from the composer: its list never runs
    /// past the space above it, which the centered composer halves (review
    /// R1-1); never shorter than a few rows.
    @Test func theSeatMenuFitsTheSpaceAboveTheComposer() {
        #expect(SeatMenuRoom.listMaxHeight(spaceAbove: 900) == HarnessMetrics.seatMenuMaxHeight)
        #expect(SeatMenuRoom.listMaxHeight(spaceAbove: 314) == 314 - SeatMenuRoom.paneChrome)
        #expect(SeatMenuRoom.listMaxHeight(spaceAbove: 100) == SeatMenuRoom.minimumList)
        #expect(SeatMenuRoom.listMaxHeight(spaceAbove: nil) == HarnessMetrics.seatMenuMaxHeight)
    }

    // MARK: Answer actions

    /// The latest answer always shows its actions; older answers on hover.
    @Test func olderAnswersShowTheirActionsOnHover() {
        #expect(AnswerActionsRow.showsActions(isLastAnswer: true, hovering: false))
        #expect(!AnswerActionsRow.showsActions(isLastAnswer: false, hovering: false))
        #expect(AnswerActionsRow.showsActions(isLastAnswer: false, hovering: true))
    }

    @Test func copyShowsACheckmarkBriefly() {
        #expect(AnswerActionButton.symbol("doc.on.doc", confirmed: false) == "doc.on.doc")
        #expect(AnswerActionButton.symbol("doc.on.doc", confirmed: true) == "checkmark")
        #expect(AnswerActionButton.confirmation > .zero && AnswerActionButton.confirmation <= .seconds(2))
    }

    // MARK: Snapshots

    @Test func snapshotOfAnEmptyChat() async throws {
        let (model, _) = try await ChatSnapshotTests.fixture()
        model.now = { Self.date(hour: 19) }
        model.newChat()
        #expect(ChatEmptyLayout.isCentered(model))
        _ = try ChatSnapshotTests.render(ChatView(model: model), name: "02e-chat-empty-centered")
    }

    /// The model menu over a centered composer stays inside the window.
    @Test func snapshotOfAnEmptyChatWithTheModelMenuOpen() async throws {
        let (model, _) = try await ChatSnapshotTests.fixture()
        model.now = { Self.date(hour: 19) }
        model.newChat()
        _ = try ChatSnapshotTests.render(ChatView(model: model, presentation: ChatPresentation(pickerOpen: true)),
                                         name: "02g-chat-empty-model-menu")
    }

    @Test func snapshotOfAnAnswersActionRow() throws {
        let answer = ChatMessageItem(id: UUID(), role: .assistant, content: "The Oakline Pro has a ten-year warranty.",
                                     model: .quick)
        let rows = VStack(alignment: .leading, spacing: MFSpacing.l) {
            MessageView(message: answer, isLastAnswer: true, stepsExpanded: false, onRegenerate: {})
            MessageView(message: answer, isLastAnswer: false, stepsExpanded: false, onRegenerate: {})
        }
        .padding(MFSpacing.xl)
        .frame(width: 720, alignment: .leading)
        .background(MFColor.surface)
        try Snapshot.render(rows, name: "02f-answer-actions", framing: .centered(width: 760))
    }
}
