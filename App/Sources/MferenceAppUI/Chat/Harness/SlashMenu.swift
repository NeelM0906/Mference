import AppKit
import MferenceDesign
import SwiftUI

/// A skill the composer offers after "/" and under "+".
public struct SkillChoice: Sendable, Hashable, Identifiable {
    /// The skill's name, which is what follows "/": a to z, digits and single hyphens.
    public var id: String
    public var title: String
    public var detail: String
    public var systemImage: String

    public init(id: String, title: String, detail: String, systemImage: String) {
        self.id = id
        self.title = title
        self.detail = detail
        self.systemImage = systemImage
    }
}

/// The skill the chat on screen uses, for its chip.
public struct SkillInUse: Sendable, Hashable {
    public var title: String
    /// Its files changed or are gone, so its instructions do not reach the model.
    public var needsReview: Bool

    public init(title: String, needsReview: Bool = false) {
        self.title = title
        self.needsReview = needsReview
    }
}

/// The skills of the chat on screen. Without choices "/" is a character like
/// any other.
public protocol SkillPickerModel: AnyObject, Observable {
    var skillChoices: [SkillChoice] { get }
    var skillInUse: SkillInUse? { get }
    /// Nil turns the skill off. False when it could not: the message then
    /// stays as typed.
    @discardableResult
    func useSkill(_ id: SkillChoice.ID?) -> Bool
}

/// The menu "/" opens (board Approval, "Typing / in the composer"). It is
/// open only while the whole message is "/" and the start of a name, or of a
/// later word in one, so a pick can never take other words with it.
public struct SlashMenu: Equatable, Sendable {
    public enum Key: Equatable, Sendable { case up, down, pick, space, escape }
    public enum Outcome: Equatable, Sendable { case passThrough, handled, pick(SkillChoice.ID) }

    /// The keys besides Return and Escape, which the composer handles anyway.
    public static let keys: Set<KeyEquivalent> = [.upArrow, .downArrow, .tab, .space]
    static let longestQuery = 64

    public private(set) var highlight = 0
    /// Closed by Escape or a click beside it, until the message is no longer a command.
    public private(set) var isClosed = false

    public init() {}

    /// What follows "/" when the message is nothing else, in lower case.
    public static func query(in draft: String) -> String? {
        let bytes = draft.utf8
        guard bytes.first == UInt8(ascii: "/"), bytes.count <= longestQuery + 1 else { return nil }
        let name = draft.dropFirst()
        guard name.allSatisfy({ $0.isASCII && ($0.isLetter || $0.isNumber || $0 == "-") }) else { return nil }
        return name.lowercased()
    }

    /// The name typed in full, then those that start with it, then those with
    /// a later word that does.
    public func rows(for draft: String, in choices: [SkillChoice]) -> [SkillChoice] {
        guard !isClosed, !choices.isEmpty, let query = Self.query(in: draft) else { return [] }
        let starting = choices.filter { $0.id.hasPrefix(query) }
        return starting.filter { $0.id == query } + starting.filter { $0.id != query }
            + choices.filter { !$0.id.hasPrefix(query) && $0.id.contains("-" + query) }
    }

    /// The highlighted row; a list that got shorter never leaves it outside.
    public func index(in rows: [SkillChoice]) -> Int { min(highlight, max(0, rows.count - 1)) }

    /// The rest of the highlighted name, shown after the caret.
    public func completion(for draft: String, in choices: [SkillChoice]) -> String? {
        let rows = rows(for: draft, in: choices)
        guard !rows.isEmpty, let query = Self.query(in: draft), !query.isEmpty else { return nil }
        let id = rows[index(in: rows)].id
        return id.hasPrefix(query) && id != query ? String(id.dropFirst(query.count)) : nil
    }

    public static func key(for key: KeyEquivalent, modifiers: EventModifiers, isRepeat: Bool) -> Key? {
        // Arrow keys carry flags of their own, so only these four count.
        guard modifiers.isDisjoint(with: [.command, .option, .control, .shift]) else { return nil }
        switch key {
        case .upArrow: return .up
        case .downArrow: return .down
        case .tab: return isRepeat ? nil : .pick
        case .space: return isRepeat ? nil : .space
        default: return nil
        }
    }

    /// `composing`: an input method is putting a character together, so every
    /// key is its own.
    public mutating func handle(_ key: Key, draft: String, choices: [SkillChoice], composing: Bool) -> Outcome {
        let rows = rows(for: draft, in: choices)
        guard !composing, !rows.isEmpty else { return .passThrough }
        let index = index(in: rows)
        switch key {
        case .up: highlight = max(0, index - 1)
        case .down: highlight = min(rows.count - 1, index + 1)
        case .escape: isClosed = true
        case .pick: return .pick(rows[index].id)
        case .space:
            // "/weekly-review what is open" in one go; half a name is only text.
            guard rows[index].id == Self.query(in: draft) else { return .passThrough }
            return .pick(rows[index].id)
        }
        return .handled
    }

    public mutating func draftChanged(to draft: String) {
        highlight = 0
        if Self.query(in: draft) == nil { isClosed = false }
    }

    public mutating func point(at index: Int) { highlight = max(0, index) }

    public mutating func close() { isClosed = true }
}

/// The skills that match, over the messages. The focus stays in the field.
struct SlashMenuView: View {
    let rows: [SkillChoice]
    let highlight: Int
    var maxHeight: CGFloat = HarnessMetrics.seatMenuMaxHeight
    let onPoint: (Int) -> Void
    let onPick: (SkillChoice.ID) -> Void

    var body: some View {
        ScrollViewReader { scroll in
            HarnessScroll {
                VStack(spacing: MFSpacing.xxs) {
                    ForEach(Array(rows.enumerated()), id: \.element.id) { index, skill in
                        row(skill, index: index).id(skill.id)
                    }
                }
                .padding(MFSpacing.s)
            }
            .onChange(of: highlight) { _, index in
                if rows.indices.contains(index) { scroll.scrollTo(rows[index].id) }
            }
        }
        .frame(width: HarnessMetrics.slashMenuWidth)
        .frame(maxHeight: maxHeight)
        .background(MFColor.surface, in: RoundedRectangle(cornerRadius: MFRadius.l))
        .overlay(RoundedRectangle(cornerRadius: MFRadius.l).strokeBorder(MFColor.hairline))
        .shadow(color: MFColor.ink.opacity(0.10), radius: MFSpacing.xl, y: MFSpacing.l)
        .task(id: rows.indices.contains(highlight) ? rows[highlight].id : nil) {
            // A letter changes the rows first and the highlight right after.
            await Task.yield()
            guard !Task.isCancelled, rows.indices.contains(highlight) else { return }
            Self.announce("\(rows[highlight].title), skill \(highlight + 1) of \(rows.count)")
        }
        .accessibilityElement(children: .contain)
        .accessibilityLabel("Skills")
    }

    private func row(_ skill: SkillChoice, index: Int) -> some View {
        let isHighlighted = index == highlight
        return Button { onPick(skill.id) } label: {
            HStack(spacing: MFSpacing.compact) {
                Image(systemName: skill.systemImage)
                    .font(MFFont.body)
                    .foregroundStyle(MFColor.accent)
                    .frame(width: HarnessMetrics.slashIconTile, height: HarnessMetrics.slashIconTile)
                    .background(isHighlighted ? MFColor.surface : MFColor.accentFillFaint,
                                in: RoundedRectangle(cornerRadius: MFRadius.m))
                VStack(alignment: .leading, spacing: MFSpacing.xxs) {
                    Text("/" + skill.id)
                        .font(MFFont.rowTitle)
                        .foregroundStyle(MFColor.ink)
                    Text(skill.detail)
                        .font(MFFont.preview)
                        .foregroundStyle(MFColor.secondary)
                }
                .lineLimit(1)
                Spacer(minLength: 0)
            }
            .padding(MFSpacing.compact)
            .background(isHighlighted ? MFColor.accentFill : .clear, in: RoundedRectangle(cornerRadius: MFRadius.m))
            .contentShape(Rectangle())
        }
        .buttonStyle(.plain)
        .onHover { if $0 { onPoint(index) } }
        .accessibilityLabel(skill.title)
        .accessibilityHint(skill.detail)
        .accessibilityAddTraits(isHighlighted ? .isSelected : [])
    }

    /// VoiceOver stays with the field, so it is told what the keys would pick
    /// and what they did.
    static func announce(_ text: String) {
        guard let window = NSApp?.keyWindow else { return }
        NSAccessibility.post(element: window, notification: .announcementRequested, userInfo: [
            .announcement: text,
            .priority: NSAccessibilityPriorityLevel.high.rawValue,
        ])
    }
}

/// "Skill: Home repairs" above the message, with a button to stop using it.
struct SkillInUseChip: View {
    let skill: SkillInUse
    let onRemove: () -> Void

    var body: some View {
        HStack(spacing: MFSpacing.xs) {
            Image(systemName: skill.needsReview ? "exclamationmark.triangle" : "wand.and.stars").imageScale(.small)
            Text("Skill: \(skill.title)" + (skill.needsReview ? " · look at it again" : "")).lineLimit(1)
            Button(action: onRemove) {
                Image(systemName: "xmark").imageScale(.small).contentShape(Rectangle())
            }
            .buttonStyle(.plain)
            .accessibilityLabel("Turn off the skill \(skill.title)")
        }
        .font(MFFont.chip)
        .foregroundStyle(skill.needsReview ? MFColor.preview : MFColor.accentStrong)
        .padding(.horizontal, MFSpacing.compact)
        .padding(.vertical, MFSpacing.xs)
        .background(skill.needsReview ? MFColor.previewFill : MFColor.accentFill, in: Capsule())
        .help(skill.needsReview ? "Its files changed, so this chat no longer follows it. Look at it on the Skills page."
              : "This chat follows the skill and has only its tools.")
        .accessibilityElement(children: .contain)
    }
}
