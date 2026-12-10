import Foundation
@testable import MferenceAppCore
@testable import MferenceAppUI
import Testing

/// The conversation follows a growing answer only while the person is at its
/// end (owner bug 2026-12-10: scrolling up during an answer snapped back).
@Suite struct ChatScrollFollowTests {
    typealias G = ChatScrollFollow.Geometry
    /// A 600-point list at its end: `scrollTo(.bottom)` rests at the
    /// content's true end (the marker sits below the list's padding).
    static let end = G(offsetY: 1400, visibleHeight: 600, contentHeight: 2000)

    @Test func tokensBelowKeepFollowing() {
        var follow = ChatScrollFollow()
        follow.observe(Self.end)
        // A token grows the content; the list scrolls to the new end.
        follow.observe(G(offsetY: 1400, visibleHeight: 600, contentHeight: 2040))
        #expect(follow.autoScrolls)
        follow.observe(G(offsetY: 1440, visibleHeight: 600, contentHeight: 2040))
        #expect(follow.autoScrolls)
        #expect(!follow.showsJumpToLatest)
    }

    @Test func anyScrollUpStopsFollowingAtOnce() {
        var follow = ChatScrollFollow()
        follow.observe(Self.end)
        // One wheel tick, still within a row of the end.
        follow.observe(G(offsetY: 1390, visibleHeight: 600, contentHeight: 2000))
        #expect(!follow.autoScrolls)
        #expect(follow.showsJumpToLatest)
        // New tokens arrive below: the reader's place holds.
        follow.observe(G(offsetY: 1390, visibleHeight: 600, contentHeight: 2400))
        #expect(!follow.autoScrolls)
        #expect(follow.showsJumpToLatest)
    }

    @Test func scrollingBackToTheEndFollowsAgain() {
        var follow = ChatScrollFollow()
        follow.observe(Self.end)
        follow.observe(G(offsetY: 900, visibleHeight: 600, contentHeight: 2000))
        follow.observe(G(offsetY: 1200, visibleHeight: 600, contentHeight: 2000))
        #expect(!follow.autoScrolls, "not yet at the end")
        follow.observe(G(offsetY: 1390, visibleHeight: 600, contentHeight: 2000))
        #expect(follow.autoScrolls)
        #expect(!follow.showsJumpToLatest)
    }

    @Test func jumpToLatestFollowsAgain() {
        var follow = ChatScrollFollow()
        follow.observe(Self.end)
        follow.observe(G(offsetY: 400, visibleHeight: 600, contentHeight: 2000))
        follow.jumpToLatest()
        #expect(follow.autoScrolls)
        #expect(!follow.showsJumpToLatest)
    }

    @Test func aGestureHoldsTheListWhileItLasts() {
        var follow = ChatScrollFollow()
        follow.observe(Self.end)
        follow.interacting(true)
        #expect(!follow.autoScrolls, "no snapping back under the person's fingers")
        #expect(!follow.showsJumpToLatest)
        follow.interacting(false)
        #expect(follow.autoScrolls, "a gesture that never left the end keeps following")
    }

    @Test func contentThatShrinksAtTheEndIsNotAScrollUp() {
        var follow = ChatScrollFollow()
        follow.observe(Self.end)
        // The progress card gives way to the answer: shorter content, the
        // offset clamps to the new end.
        follow.observe(G(offsetY: 1200, visibleHeight: 600, contentHeight: 1800))
        #expect(follow.autoScrolls)
    }

    @Test func aShorterListAboveTheComposerIsNotAScrollUp() {
        var follow = ChatScrollFollow()
        follow.observe(Self.end)
        // The load card appears above the composer: less height, same offset.
        follow.observe(G(offsetY: 1400, visibleHeight: 480, contentHeight: 2000))
        #expect(follow.autoScrolls)
    }

    @Test func aTallerListAtTheEndIsNotAScrollUp() {
        var follow = ChatScrollFollow()
        follow.observe(Self.end)
        // The load card goes away: more height, the offset clamps to the end.
        follow.observe(G(offsetY: 1300, visibleHeight: 700, contentHeight: 2000))
        #expect(follow.autoScrolls)
    }

    /// The list's own scroll after a token comes in its own update, after
    /// the growth: it lands on the true end, never above where the person
    /// was (review R1-1, R3-1).
    @Test func aTokenThenTheListsOwnScrollKeepsFollowing() {
        var follow = ChatScrollFollow()
        follow.observe(G(offsetY: 900, visibleHeight: 600, contentHeight: 2000))
        follow.observe(Self.end)
        #expect(follow.autoScrolls)
        for step in 1...5 {
            let content = 2000 + Double(step) * 20
            follow.observe(G(offsetY: content - 620, visibleHeight: 600, contentHeight: content))
            follow.observe(G(offsetY: content - 600, visibleHeight: 600, contentHeight: content))
            #expect(follow.autoScrolls)
        }
        #expect(!follow.showsJumpToLatest)
        // From the true end, a small scroll up stops following too.
        follow.observe(G(offsetY: 1490, visibleHeight: 600, contentHeight: 2100))
        #expect(!follow.autoScrolls)
    }

    /// The elastic bounce past either edge springs back: not a scroll up
    /// (review R1-2).
    @Test func theBounceAtAnEdgeIsNotAScrollUp() {
        var follow = ChatScrollFollow()
        follow.observe(G(offsetY: 1400, visibleHeight: 600, contentHeight: 2000))
        follow.observe(G(offsetY: 1460, visibleHeight: 600, contentHeight: 2000))
        follow.observe(G(offsetY: 1400, visibleHeight: 600, contentHeight: 2000))
        #expect(follow.autoScrolls)
        // A chat shorter than the list bounces at its top.
        var short = ChatScrollFollow()
        short.observe(G(offsetY: 0, visibleHeight: 600, contentHeight: 300))
        short.observe(G(offsetY: -30, visibleHeight: 600, contentHeight: 300))
        short.observe(G(offsetY: 0, visibleHeight: 600, contentHeight: 300))
        #expect(short.autoScrolls)
        #expect(!short.showsJumpToLatest)
    }

    /// Sending, and opening a chat, jump to the end and follow; an answer
    /// that finishes does not move a reader who scrolled up.
    @MainActor
    @Test func sendingJumpsAndAFinishedAnswerDoesNot() async throws {
        let container = try AppModelContainer.inMemory()
        let service = ScriptedEngineService(fallback: .init(content: "Hi.", chunk: 1, delay: .milliseconds(5)))
        let chat = ChatViewModel(service: service, store: ConversationStore(container: container))
        let empty = ChatScrollFollow.jumpKey(chat)

        chat.draft = "Hello"
        chat.send()
        let sent = ChatScrollFollow.jumpKey(chat)
        #expect(sent != empty)
        await chat.waitUntilIdle()
        #expect(ChatScrollFollow.jumpKey(chat) == sent, "the answer's end is not a jump")

        let id = try #require(chat.selectedID)
        chat.newChat()
        #expect(ChatScrollFollow.jumpKey(chat) != sent)
        chat.select(id)
        #expect(ChatScrollFollow.jumpKey(chat) == sent)
    }

    /// Reasoning and tool rows grow the answer too, so they scroll it while
    /// following.
    @MainActor
    @Test func reasoningAndToolRowsCountAsGrowth() async throws {
        let container = try AppModelContainer.inMemory()
        let service = ScriptedEngineService(replies: [
            // Long enough that it cannot finish unseen while another suite
            // holds the main actor; stopped once seen.
            .init(content: "Done.", reasoning: String(repeating: "Think. ", count: 400), chunk: 2,
                  delay: .milliseconds(50)),
        ])
        let chat = ChatViewModel(service: service, store: ConversationStore(container: container))
        #expect(ChatScrollFollow.growth(chat) == nil)
        chat.draft = "Why?"
        chat.send()
        await waitUntil("reasoning on screen") { (ChatScrollFollow.growth(chat)?.reasoning ?? 0) > 0 }
        let thinking = try #require(ChatScrollFollow.growth(chat))
        #expect(thinking.content == 0, "reasoning alone grows the answer")
        #expect(thinking.steps == 0)
        chat.stop()
        await chat.waitUntilIdle()
        #expect(ChatScrollFollow.growth(chat) == nil)
    }
}
