import Foundation
import MferenceAppCore
import MferenceDesign
import SwiftUI

/// Suggested numbers are not evidence. Only a person can request the
/// original passages, which are resolved through the saved picker index.
struct ReviewInspection {
    struct Passage {
        let number: Int
        let source: ReviewExcerpt
        let text: String
    }

    private var choice: (session: UUID, answer: UUID, store: ObjectIdentifier, revision: Int, numbers: [Int])?
    init() {}
    var isConfirmed: Bool { choice != nil }

    static func groups(_ answer: ChatMessageItem, in chat: ChatViewModel) -> [[Int]] {
        guard let reading = chat.noteReview(for: answer) else { return [] }
        return groups(in: answer.content, count: reading.count)
    }

    // Only suggest complete, ordinary text markers. No Markdown target or
    // model-written URL can become a navigation action.
    private static func groups(in answer: String, count: Int) -> [[Int]] {
        var groups = [[Int]]()
        var seen = Set<[Int]>()
        for block in MarkdownBlock.parse(answer) {
            let parts: [String]
            switch block {
            case .paragraph(let line): parts = [line]
            case .bulletList(let items), .orderedList(_, let items): parts = items
            default: continue
            }
            for part in parts {
                guard !part.contains("`"), !part.contains("\\"), !part.contains("]("),
                      !part.contains("]["), !part.contains("]:"), !part.contains("<") else { continue }
                // Nested or unmatched brackets could disguise a partial
                // member of a malformed group as a separate marker.
                let residue = part.replacing(/\[[^\[\]]*\]/, with: "")
                guard !residue.contains("["), !residue.contains("]") else { continue }
                for match in part.matches(of: /\[Source [1-9][0-9]*(?:, Source [1-9][0-9]*)*\]/) {
                    let before = part[..<match.range.lowerBound].last
                    let after = part[match.range.upperBound...].first
                    guard before?.isWhitespace != false,
                          after == nil || after?.isWhitespace == true || after.map({ ".,!?".contains($0) }) == true else { continue }
                    let raw = String(match.output.dropFirst("[Source ".count).dropLast())
                    let tokens = raw.components(separatedBy: ", Source ")
                    let numbers = tokens.compactMap { Int($0) }
                    guard numbers.count == tokens.count, numbers.allSatisfy({ $0 > 0 && $0 <= count }),
                          Set(numbers).count == numbers.count, seen.insert(numbers).inserted else { continue }
                    groups.append(numbers)
                }
            }
        }
        return groups
    }

    mutating func confirm(_ group: [Int], for answer: ChatMessageItem, in chat: ChatViewModel, notes: NoteStore) {
        choice = nil
        guard !Task.isCancelled, chat.selectedID != nil, chat.store.container === notes.container,
              Self.groups(answer, in: chat).contains(group) else { return }
        choice = (chat.reviewSession, answer.id, ObjectIdentifier(notes), notes.revision, group)
    }

    mutating func cancel() { choice = nil }

    func excerpts(_ answer: ChatMessageItem, in chat: ChatViewModel, notes: NoteStore) -> [Passage]? {
        guard !Task.isCancelled, let choice, choice.session == chat.reviewSession, choice.answer == answer.id,
              choice.store == ObjectIdentifier(notes), choice.revision == notes.revision,
              chat.store.container === notes.container,
              let reading = chat.noteReview(for: answer) else { return nil }
        var result: [Passage] = []
        for number in choice.numbers {
            guard let location = reading.location(number),
                  let current = ReviewExcerpt.current(location, in: notes),
                  let selection = current.reviewSelection,
                  let text = reading.sentText(number, matching: selection) else { return nil }
            result.append(Passage(number: number, source: current, text: text))
        }
        return result
    }

    static func canInspect(_ notes: NotesModel, in chat: ChatViewModel) -> Bool {
        guard notes.editor.saveState == .saved, notes.pendingDeletion == nil,
              notes.store.container === chat.store.container else { return false }
        if let id = notes.selectedNoteID, notes.voice.isDictating?(id) == true { return false }
        return true
    }

    func open(_ number: Int, for answer: ChatMessageItem, in chat: ChatViewModel, notes: NotesModel) -> Bool {
        guard Self.canInspect(notes, in: chat),
              let fresh = excerpts(answer, in: chat, notes: notes.store),
              let row = fresh.first(where: { $0.number == number }),
              SourceReview.openIfCurrent(row.source, in: notes),
              notes.selectedNoteID == row.source.hit.noteID else { return false }
        if case .transcript(let id, _) = row.source.hit.match { return notes.revealedSegmentID == id }
        return true
    }
}

struct ReviewExcerptsButton: View {
    let chat: ChatViewModel
    let answer: ChatMessageItem
    @Environment(ScreenModels.self) private var screens: ScreenModels?
    @Environment(ShellModel.self) private var shell: ShellModel?
    @Environment(\.scenePhase) private var phase
    @State private var showing = false
    @State private var review = ReviewInspection()

    var body: some View {
        if let notes = screens?.notes, !chat.isGenerating, ReviewInspection.canInspect(notes, in: chat) {
            let groups = ReviewInspection.groups(answer, in: chat)
            if !groups.isEmpty {
                Button("Compare sent excerpts…") {
                    review.cancel()
                    showing = true
                }
                .buttonStyle(.plain)
                .font(MFFont.calloutEmphasis)
                .foregroundStyle(MFColor.accent)
                .accessibilityIdentifier("notes.compare")
                .popover(isPresented: $showing) { panel(groups, notes: notes) }
                .onChange(of: showing) { if !showing { review.cancel() } }
                .onChange(of: phase) { if phase != .active { close() } }
                .onChange(of: notes.store.revision) { close() }
                .onChange(of: chat.reviewSession) { close() }
                .onDisappear { close() }
            }
        }
    }

    private func close() {
        review.cancel()
        showing = false
    }

    private func panel(_ groups: [[Int]], notes: NotesModel) -> some View {
        VStack(alignment: .leading, spacing: MFSpacing.m) {
            Text("Compare with your message").font(MFFont.headline)
            Text("The assistant wrote these numbers. Check each claim against the excerpts you sent.")
                .font(MFFont.callout).foregroundStyle(MFColor.secondary)
            ScrollView {
                VStack(alignment: .leading, spacing: MFSpacing.m) {
                    if !review.isConfirmed {
                        ForEach(groups, id: \.self) { group in
                            let numbers = group.map { String($0) }.joined(separator: ", ")
                            Button(group.count == 1 ? "Show source " + numbers : "Show sources " + numbers) {
                                review.confirm(group, for: answer, in: chat, notes: notes.store)
                            }
                        }
                    } else if ReviewInspection.canInspect(notes, in: chat), let passages = review.excerpts(answer, in: chat, notes: notes.store) {
                        ForEach(passages, id: \.number) { passage in
                            Text("Source \(passage.number)").font(MFFont.calloutEmphasis)
                            Text(verbatim: passage.text).textSelection(.enabled).font(MFFont.body)
                            Button("Open current note") {
                                guard let shell, review.open(passage.number, for: answer, in: chat, notes: notes) else {
                                    close()
                                    return
                                }
                                close()
                                shell.show(.notes)
                            }
                            .accessibilityLabel("Open current note for source \(passage.number)")
                            Divider()
                        }
                    } else {
                        Text("An excerpt changed or is unavailable.")
                    }
                }
                .frame(maxWidth: .infinity, alignment: .leading)
            }
            .frame(maxHeight: 280)
            Button(review.isConfirmed ? "Done" : "Cancel") { close() }
                .keyboardShortcut(.cancelAction)
        }
        .padding(MFSpacing.l)
        .frame(width: 390)
    }
}
