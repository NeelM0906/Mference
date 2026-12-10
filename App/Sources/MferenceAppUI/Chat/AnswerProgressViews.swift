import MferenceAppCore
import MferenceDesign
import SwiftUI

/// "Working on it · 0:41" with Answer now and Stop, the steps finished so
/// far and the one in progress (board 2, while it works).
struct AnswerProgressCard: View {
    let progress: AnswerProgress
    let steps: [ChatStep]
    let onAnswerNow: () -> Void
    let onStop: () -> Void

    private var text: AnswerProgressText { AnswerProgressText(steps: steps, activity: progress.activity) }

    var body: some View {
        VStack(alignment: .leading, spacing: MFSpacing.s + MFSpacing.xxs) {
            header
            VStack(alignment: .leading, spacing: MFSpacing.s) {
                ForEach(Array(text.done.enumerated()), id: \.offset) { index, line in
                    StepLine(text: line, isActive: false, isFailed: text.failedLines.contains(index))
                }
                StepLine(text: text.active, isActive: true)
            }
            .accessibilityElement(children: .contain)
            .accessibilityLabel("Steps")
            if progress.offersAnswerNow {
                VStack(alignment: .leading, spacing: MFSpacing.s) {
                    Rectangle().fill(MFColor.hairlineFaint).frame(height: MFLayout.hairline)
                    Text(text.answerNowNote)
                        .font(MFFont.caption)
                        .foregroundStyle(MFColor.tertiary)
                        .fixedSize(horizontal: false, vertical: true)
                }
            }
        }
        .padding(MFSpacing.l - MFSpacing.xxs)
        .frame(maxWidth: .infinity, alignment: .leading)
        .background(MFColor.surface, in: RoundedRectangle(cornerRadius: MFRadius.l))
        .overlay(RoundedRectangle(cornerRadius: MFRadius.l).strokeBorder(MFColor.hairline))
    }

    private var header: some View {
        HStack(spacing: MFSpacing.s) {
            Text("Working on it")
                .font(MFFont.rowTitle)
                .foregroundStyle(MFColor.ink)
            TimelineView(.periodic(from: progress.startedAt, by: 1)) { context in
                Text("· \(Self.clock(context.date.timeIntervalSince(progress.startedAt)))")
                    .font(MFFont.caption.monospacedDigit())
                    .foregroundStyle(MFColor.tertiary)
                    .accessibilityLabel("\(Int(max(0, context.date.timeIntervalSince(progress.startedAt)))) seconds")
            }
            Spacer(minLength: MFSpacing.s)
            if progress.offersAnswerNow {
                Button("Answer now", action: onAnswerNow)
                    .buttonStyle(.mfPrimary)
                    .accessibilityHint("Stops searching and writes the answer from what it has found")
            }
            Button("Stop", action: onStop)
                .buttonStyle(.mfSecondary)
                .accessibilityHint("Stops the answer")
        }
    }

    /// "0:41", "1:12".
    static func clock(_ interval: TimeInterval) -> String {
        let seconds = Int(max(0, interval))
        return "\(seconds / 60):" + String(format: "%02d", seconds % 60)
    }
}

/// One line of the step list: a check when done, a warning when it failed,
/// a spinner while it runs.
private struct StepLine: View {
    let text: String
    let isActive: Bool
    var isFailed = false

    var body: some View {
        HStack(alignment: .firstTextBaseline, spacing: MFSpacing.s + MFSpacing.xxs) {
            Group {
                if isActive {
                    ProgressView().controlSize(.mini)
                } else if isFailed {
                    Image(systemName: "exclamationmark.triangle")
                        .font(MFFont.caption.weight(.semibold))
                        .foregroundStyle(MFColor.preview)
                } else {
                    Image(systemName: "checkmark")
                        .font(MFFont.caption.weight(.semibold))
                        .foregroundStyle(MFColor.success)
                }
            }
            .frame(width: MFSpacing.l, alignment: .center)
            .accessibilityHidden(true)
            Text(text)
                .font(MFFont.callout)
                .foregroundStyle(isActive ? MFColor.secondary : MFColor.ink)
                .lineLimit(2)
        }
        .accessibilityElement(children: .combine)
        .accessibilityValue(isActive ? "In progress" : isFailed ? "Did not work" : "Done")
    }
}

/// An answer stopped after searching and before any text (board 2): says
/// so, and offers to answer from what was read or to start again.
struct StoppedBeforeAnsweringCard: View {
    let steps: [ChatStep]
    /// The actions, on the chat's last answer only.
    let onAnswer: (() -> Void)?
    let onRetry: (() -> Void)?

    var body: some View {
        VStack(alignment: .leading, spacing: MFSpacing.s) {
            Text("Stopped before answering")
                .font(MFFont.rowTitle)
                .foregroundStyle(MFColor.ink)
            Text(ChatStepsSummary.stoppedDetail(steps: steps))
                .font(MFFont.callout)
                .foregroundStyle(MFColor.secondary)
                .lineSpacing(MFLineSpacing.normal)
                .fixedSize(horizontal: false, vertical: true)
            if onAnswer != nil || onRetry != nil {
                HStack(spacing: MFSpacing.s) {
                    if let onAnswer {
                        Button("Answer from what it read", action: onAnswer)
                            .buttonStyle(.mfPrimary)
                    }
                    if let onRetry {
                        Button("Try again", action: onRetry)
                            .buttonStyle(.mfSecondary)
                    }
                }
                .padding(.top, MFSpacing.xs)
            }
        }
        .padding(MFSpacing.l - MFSpacing.xxs)
        .frame(maxWidth: .infinity, alignment: .leading)
        .background(MFColor.approvalFill, in: RoundedRectangle(cornerRadius: MFRadius.l))
        .overlay(RoundedRectangle(cornerRadius: MFRadius.l).strokeBorder(MFColor.approvalBorder))
        .accessibilityElement(children: .contain)
    }
}

/// The sources under a web answer (board 3): the pages it read as cards
/// under "Read N pages", the sources it cited from snippets as chips, and
/// how many results it saw only as snippets.
struct SourcesSection: View {
    let citations: [ChatCitation]
    let steps: [ChatStep]

    /// A chat numbers its sources across answers: each answer's chips show
    /// the chat's numbers, which may start above 1 and skip, in order.
    static func ordered(_ citations: [ChatCitation]) -> [ChatCitation] {
        citations.sorted { $0.number < $1.number }
    }

    private var read: [ChatCitation] { Self.ordered(citations).filter(\.isRead) }
    private var skimmed: [ChatCitation] { Self.ordered(citations).filter { !$0.isRead } }

    var body: some View {
        if read.isEmpty {
            SourcesRow(citations: Self.ordered(citations))
        } else {
            VStack(alignment: .leading, spacing: MFSpacing.s) {
                Text(read.count == 1 ? "READ 1 PAGE" : "READ \(read.count) PAGES")
                    .font(MFFont.sectionHeader)
                    .tracking(MFFont.sectionHeaderTracking)
                    .foregroundStyle(MFColor.tertiary)
                    .accessibilityLabel(read.count == 1 ? "Read 1 page" : "Read \(read.count) pages")
                    .accessibilityAddTraits(.isHeader)
                LazyVGrid(columns: Array(repeating: GridItem(.flexible(), spacing: MFSpacing.s + MFSpacing.xxs),
                                         count: min(3, read.count)),
                          alignment: .leading, spacing: MFSpacing.s + MFSpacing.xxs) {
                    ForEach(read) { ReadPageCard(citation: $0) }
                }
                if !skimmed.isEmpty {
                    SourcesRow(citations: skimmed)
                }
                Text(footnote)
                    .font(MFFont.caption)
                    .foregroundStyle(MFColor.tertiary)
            }
            .padding(.top, MFSpacing.xs)
            .accessibilityElement(children: .contain)
            .accessibilityLabel("Sources")
        }
    }

    private var footnote: String {
        [ChatStepsSummary.skimmedNote(steps: steps), "pages fetched by this Mac"].compactMap { $0 }
            .joined(separator: " · ")
    }
}

/// One page the answer read: "1 · reuters.com" over its title.
private struct ReadPageCard: View {
    let citation: ChatCitation
    @Environment(\.openURL) private var openURL

    var body: some View {
        Button {
            openURL(citation.url)
        } label: {
            VStack(alignment: .leading, spacing: MFSpacing.xxs + 1) {
                Text("\(citation.number) · \(citation.site)")
                    .font(MFFont.caption)
                    .foregroundStyle(MFColor.accent)
                    .lineLimit(1)
                Text(citation.title)
                    .font(MFFont.callout)
                    .foregroundStyle(MFColor.ink)
                    .lineLimit(1)
            }
            .padding(.horizontal, MFSpacing.m)
            .padding(.vertical, MFSpacing.s + MFSpacing.xxs)
            .frame(maxWidth: .infinity, alignment: .leading)
            .background(MFColor.surface, in: RoundedRectangle(cornerRadius: MFRadius.m))
            .overlay(RoundedRectangle(cornerRadius: MFRadius.m).strokeBorder(MFColor.hairline))
            .contentShape(RoundedRectangle(cornerRadius: MFRadius.m))
        }
        .buttonStyle(.plain)
        .help(citation.url.absoluteString)
        .accessibilityLabel("Source \(citation.number), \(citation.title), read from \(citation.site)")
        .accessibilityHint("Opens \(citation.site) in your browser")
    }
}
