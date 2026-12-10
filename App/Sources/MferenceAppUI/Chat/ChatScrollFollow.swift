import Foundation
import MferenceAppCore
import MferenceDesign

/// Whether the conversation follows a growing answer (owner decision
/// 2026-12-10): only while the person is at its end. Any scroll up, by
/// wheel, trackpad, keyboard or scroll bar, stops following at once and
/// keeps the place; scrolling back to the end, "Jump to latest", sending
/// a message or opening a chat follows again.
struct ChatScrollFollow: Equatable {
    struct Geometry: Equatable {
        var offsetY: Double
        var visibleHeight: Double
        var contentHeight: Double
    }

    /// What grows an answer on screen: its text, its reasoning, its tool rows.
    struct Growth: Equatable {
        var content: Int
        var reasoning: Int
        var steps: Int
    }

    /// What, when it changes, jumps to the end: the chat on screen and its
    /// last message from the person.
    struct JumpKey: Equatable {
        var chat: UUID?
        var lastSent: UUID?
    }

    private(set) var isFollowing = true
    private var isInteracting = false
    private var last: Geometry?

    /// Scroll to the end as the answer grows.
    var autoScrolls: Bool { isFollowing && !isInteracting }
    var showsJumpToLatest: Bool { !isFollowing }

    /// Movement smaller than this is layout rounding, not a scroll.
    private static let jitter = 0.5

    mutating func observe(_ raw: Geometry) {
        // The elastic bounce past either edge reads as the edge.
        let geometry = Self.clamped(raw)
        defer { last = geometry }
        guard let last else { return }
        // Settling from the true end to where `scrollTo(.bottom)` rests
        // (the list's bottom padding above it) is the list's own scroll.
        if Self.distanceFromEnd(last) <= Self.jitter, Self.distanceFromEnd(geometry) <= Self.restSlack { return }
        // Shorter content or a taller list clamps the offset at the end:
        // that is layout, not the person scrolling up.
        let clamped = geometry.contentHeight < last.contentHeight - Self.jitter
            || geometry.visibleHeight > last.visibleHeight + Self.jitter
        if geometry.offsetY < last.offsetY - Self.jitter, !clamped {
            isFollowing = false
        } else if geometry.offsetY > last.offsetY + Self.jitter, Self.isAtEnd(geometry) {
            isFollowing = true
        }
    }

    /// A wheel or trackpad gesture began or ended: the list never moves
    /// under it.
    mutating func interacting(_ active: Bool) {
        isInteracting = active
    }

    mutating func jumpToLatest() {
        isFollowing = true
        isInteracting = false
    }

    /// A different chat: start from its end, following.
    mutating func reset() {
        self = ChatScrollFollow()
    }

    /// Where `scrollTo(.bottom)` rests, short of the content's end: the
    /// list's bottom padding.
    static let restSlack = MFSpacing.xl + 1

    static func clamped(_ geometry: Geometry) -> Geometry {
        var clamped = geometry
        let maxOffset = max(0, geometry.contentHeight - geometry.visibleHeight)
        clamped.offsetY = min(max(geometry.offsetY, 0), maxOffset)
        return clamped
    }

    static func distanceFromEnd(_ geometry: Geometry) -> Double {
        max(0, geometry.contentHeight - geometry.visibleHeight - geometry.offsetY)
    }

    /// The end is in view: within the list's bottom padding (where
    /// `scrollTo(.bottom)` rests) plus about one row.
    static func isAtEnd(_ geometry: Geometry) -> Bool {
        geometry.offsetY + geometry.visibleHeight >= geometry.contentHeight - (MFSpacing.xl + 44)
    }

    @MainActor static func jumpKey(_ model: ChatViewModel) -> JumpKey {
        JumpKey(chat: model.selectedID, lastSent: model.messages.last(where: { $0.role == .user })?.id)
    }

    @MainActor static func growth(_ model: ChatViewModel) -> Growth? {
        model.visibleStreaming.map {
            Growth(content: $0.content.count, reasoning: $0.reasoning?.count ?? 0, steps: $0.steps.count)
        }
    }
}
