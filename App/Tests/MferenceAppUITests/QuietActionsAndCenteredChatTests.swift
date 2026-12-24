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

    @Test func aDraftAndValidationErrorKeepTodayVisible() throws {
        let container = try AppModelContainer.inMemory()
        let chat = ChatViewModel(service: ScriptedEngineService(), store: ConversationStore(container: container))
        chat.draft = "Hello\nWhat is next?"
        #expect(ChatEmptyLayout.isCentered(chat))
        chat.errorMessage = "Mference could not save this message."
        #expect(ChatEmptyLayout.isCentered(chat))
        #expect(chat.draft == "Hello\nWhat is next?")
    }

    @Test func menusMoveIntoAvailableSpaceWithoutMovingTheComposer() {
        #expect(SeatMenuRoom.topGuide(homeRoom: 480, composer: 126, menu: 250) == -126)
        #expect(SeatMenuRoom.topGuide(homeRoom: 380, composer: 260, menu: 220) == -160)
        #expect(SeatMenuRoom.topGuide(homeRoom: nil, composer: 126, menu: 240) == 240 + MFSpacing.s)
    }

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


    @Test func exactTableValuesFitNarrowAndWideChats() throws {
        let csv = """
        Ref,Site,Owner,Status,Next step,Due
        RS-408,Cove,Ana,Waiting,Call the reception desk about the delivery to the west door,
        RS-302,Brighton,Ren,Approved,Check the booking,2027-06-10
        """
        let file = ChatAttachment(filename: "visits.csv", kind: .document,
                                  byteCount: Int64(csv.utf8.count), text: csv)
        let rows = file.identifierRows(in: "RS-408 and RS-302")
        try #require(rows.count == 2)
        let view = HStack(alignment: .top, spacing: MFSpacing.xl) {
            TableMatchValues(rows: rows).frame(width: 280)
            TableMatchValues(rows: rows).frame(width: ChatMetrics.bubbleWidth)
        }
        .padding(MFSpacing.l)
        .background(MFColor.surface)
        _ = try ChatSnapshotTests.render(view, name: "table-matches")
    }

    @Test func snapshotOfAnAnswersActionRow() throws {
        let answer = ChatMessageItem(id: UUID(), role: .assistant, content: "The Oakline Pro has a ten-year warranty.",
                                     model: .gemma4_12b)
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
