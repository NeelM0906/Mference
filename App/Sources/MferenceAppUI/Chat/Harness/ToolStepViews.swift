import MferenceDesign
import SwiftUI

/// Opens what a change tool made ("Open in Mail"), like `OpenURLAction`.
struct OpenToolTargetAction {
    let handler: @MainActor @Sendable (ToolOpenTarget) -> Void

    func callAsFunction(_ target: ToolOpenTarget) { handler(target) }
}

extension EnvironmentValues {
    /// Nil hides the row's Open button (previews, snapshots).
    @Entry var openToolTarget: OpenToolTargetAction? = nil
}

/// One answer's tool activity folded under one line (board 6): "Searched the
/// web 4 times and read 3 pages · 14.6 s". Open while it runs, collapsed
/// once the answer arrives; the answer stays visible below it.
struct ToolStepGroupView: View {
    let group: ToolStepGroup
    @State private var isExpanded: Bool
    @State private var showsAll = false

    init(group: ToolStepGroup, isExpanded: Bool? = nil) {
        self.group = group
        // A running group stays open; a finished one folds.
        _isExpanded = State(initialValue: isExpanded ?? group.isRunning)
    }


    var body: some View {
        VStack(alignment: .leading, spacing: MFSpacing.snug) {
            Button {
                isExpanded.toggle()
            } label: {
                HStack(spacing: MFSpacing.s) {
                    Image(systemName: isExpanded ? "chevron.down" : "chevron.right")
                        .imageScale(.small)
                        .frame(width: HarnessMetrics.checkWidth)
                    Text(group.title)
                    if let trailing = group.trailingText {
                        Text("· \(trailing)").foregroundStyle(MFColor.tertiary)
                    }
                    if group.isRunning {
                        ProgressView().controlSize(.mini)
                    }
                }
                .font(MFFont.callout)
                .foregroundStyle(MFColor.secondary)
                .padding(.vertical, MFSpacing.xxs)
                .contentShape(Rectangle())
            }
            .buttonStyle(.plain)
            .accessibilityLabel(group.title + (group.trailingText.map { ", \($0)" } ?? ""))
            .accessibilityValue(isExpanded ? "Expanded" : "Collapsed")
            .accessibilityHint("Shows each tool step")

            if isExpanded {
                VStack(alignment: .leading, spacing: MFSpacing.xxs) {
                    ForEach(group.visibleRows(showsAll: showsAll)) { row in
                        ToolStepRowView(row: row)
                    }
                    if !showsAll, let showMore = group.showMoreTitle {
                        Button(showMore) { showsAll = true }
                            .buttonStyle(.plain)
                            .font(MFFont.preview.weight(.medium))
                            .foregroundStyle(MFColor.accent)
                            .padding(.vertical, MFSpacing.xs)
                    }
                }
                .padding(.leading, MFSpacing.m)
                .overlay(alignment: .leading) {
                    Rectangle().fill(MFColor.hairline).frame(width: ChatMetrics.hairlineWidth)
                }
                .padding(.leading, HarnessMetrics.toolRowIndent)
            } else if !group.rowsShownFolded.isEmpty {
                // Folded, a change that can be opened stays in view.
                VStack(alignment: .leading, spacing: MFSpacing.xxs) {
                    ForEach(group.rowsShownFolded) { row in
                        ToolStepRowView(row: row)
                    }
                }
                .padding(.leading, MFSpacing.m)
                .padding(.leading, HarnessMetrics.toolRowIndent)
            }
        }
        .accessibilityElement(children: .contain)
        .onChange(of: group.isRunning) { wasRunning, isRunning in
            isExpanded = ToolStepGroup.isExpanded(current: isExpanded, wasRunning: wasRunning, isRunning: isRunning)
        }
    }
}

/// One line per step: what, on what, outcome. A step with output opens it.
struct ToolStepRowView: View {
    let row: ToolStepRow
    @State private var showsOutput: Bool
    @Environment(\.openToolTarget) private var openTarget

    init(row: ToolStepRow, showsOutput: Bool = false) {
        self.row = row
        _showsOutput = State(initialValue: showsOutput)
    }

    var body: some View {
        VStack(alignment: .leading, spacing: MFSpacing.xs) {
            HStack(spacing: MFSpacing.s) {
                Group {
                    if row.output != nil {
                        Button { showsOutput.toggle() } label: { line }
                            .buttonStyle(.plain)
                    } else {
                        line
                    }
                }
                .accessibilityElement(children: .ignore)
                .accessibilityLabel("\(row.kind.title), \(row.subject)")
                .accessibilityValue(row.outcomeText ?? "")
                .accessibilityHint(row.output == nil ? "" : showsOutput ? "Hides the output" : "Shows the output")
                if let target = row.open, let openTarget {
                    Button(target.buttonTitle) { openTarget(target) }
                        .buttonStyle(.plain)
                        .font(MFFont.preview.weight(.medium))
                        .foregroundStyle(MFColor.accent)
                        .fixedSize()
                        .accessibilityHint(target.accessibilityHint)
                }
            }
            if showsOutput, let output = row.output {
                OutputFoldView(text: output)
            }
        }
    }

    private var line: some View {
        HStack(spacing: MFSpacing.s) {
            Image(systemName: row.kind.systemImage)
                .font(MFFont.caption)
                .foregroundStyle(MFColor.tertiary)
                .frame(width: HarnessMetrics.metricIcon)
            Text(row.kind.title)
                .font(MFFont.preview.weight(.medium))
                .foregroundStyle(MFColor.ink)
            Text(row.subject)
                .font(MFFont.preview)
                .foregroundStyle(MFColor.secondary)
                .lineLimit(1)
                .truncationMode(.middle)
            Spacer(minLength: MFSpacing.s)
            outcome
        }
        .frame(height: HarnessMetrics.toolRowHeight)
        .contentShape(Rectangle())
    }

    @ViewBuilder
    private var outcome: some View {
        switch row.outcome {
        case .failed(let reason):
            HStack(spacing: MFSpacing.xs + 1) {
                Circle().fill(MFColor.danger).frame(width: MFSpacing.snug, height: MFSpacing.snug)
                Text(reason)
            }
            .font(MFFont.preview)
            .foregroundStyle(MFColor.secondary)
            .padding(.horizontal, MFSpacing.s)
            .padding(.vertical, MFSpacing.xxs / 2)
            .background(MFColor.fill, in: Capsule())
        case .running:
            ProgressView().controlSize(.mini)
        default:
            if let text = row.outcomeText {
                Text(text)
                    .font(MFFont.preview)
                    .foregroundStyle(Self.outcomeColor(row.outcome))
                    .lineLimit(1)
            }
        }
    }

    static func outcomeColor(_ outcome: ToolStepOutcome) -> Color {
        switch outcome {
        case .reminded, .waitingForYou: MFColor.preview
        case .declined: MFColor.secondary
        default: MFColor.tertiary
        }
    }
}

/// Long output: its first and last lines with the count in between (board
/// 6). Wide lines scroll sideways in their own box.
struct OutputFoldView: View {
    let text: String
    @State private var showsAll = false

    var body: some View {
        let fold = OutputFold(text)
        VStack(alignment: .leading, spacing: 0) {
            if showsAll || !fold.isFolded {
                lines(text.components(separatedBy: "\n"))
            } else {
                lines(fold.head)
                HStack(spacing: MFSpacing.compact) {
                    Text(fold.hiddenText)
                    Button("Show all") { showsAll = true }
                        .buttonStyle(.plain)
                        .font(MFFont.caption.weight(.medium))
                        .foregroundStyle(MFColor.accent)
                        .accessibilityHint("Shows all \(fold.head.count + fold.hiddenCount + fold.tail.count) lines")
                    Spacer(minLength: 0)
                }
                .font(MFFont.caption)
                .foregroundStyle(MFColor.tertiary)
                .padding(.horizontal, MFSpacing.m)
                .padding(.vertical, MFSpacing.xs)
                .background(MFColor.sidebar)
                lines(fold.tail)
            }
        }
        .padding(.vertical, MFSpacing.xs)
        .background(MFColor.surface, in: RoundedRectangle(cornerRadius: MFRadius.m))
        .overlay(RoundedRectangle(cornerRadius: MFRadius.m).strokeBorder(MFColor.hairline))
        .clipShape(RoundedRectangle(cornerRadius: MFRadius.m))
        .accessibilityElement(children: .contain)
        .accessibilityLabel("Tool output")
    }

    private func lines(_ lines: [String]) -> some View {
        HarnessScroll(.horizontal) {
            Text(lines.joined(separator: "\n"))
                .font(MFFont.caption.monospaced())
                .foregroundStyle(MFColor.secondary)
                .lineSpacing(MFLineSpacing.tight)
                .textSelection(.enabled)
                .fixedSize()
                .padding(.horizontal, MFSpacing.m)
                .padding(.vertical, MFSpacing.xxs)
        }
    }
}

/// "18 earlier messages summarized · Show summary" (board 6). The full chat
/// stays on screen; only the model reads the summary in their place.
struct SummaryDividerView: View {
    let item: SummaryDividerItem
    @State private var showsSummary: Bool

    init(item: SummaryDividerItem, showsSummary: Bool = false) {
        self.item = item
        _showsSummary = State(initialValue: showsSummary)
    }

    var body: some View {
        VStack(alignment: .leading, spacing: MFSpacing.m) {
            HStack(spacing: MFSpacing.m) {
                line
                HStack(spacing: MFSpacing.snug) {
                    Text(item.title).foregroundStyle(MFColor.tertiary)
                    Button(showsSummary ? "Hide summary" : "Show summary") { showsSummary.toggle() }
                        .buttonStyle(.plain)
                        .font(MFFont.preview.weight(.medium))
                        .foregroundStyle(MFColor.accent)
                }
                .font(MFFont.preview)
                .fixedSize()
                line
            }
            if showsSummary {
                Text(item.summary)
                    .font(MFFont.preview)
                    .foregroundStyle(MFColor.secondary)
                    .lineSpacing(MFLineSpacing.normal)
                    .textSelection(.enabled)
                    .fixedSize(horizontal: false, vertical: true)
                    .frame(maxWidth: .infinity, alignment: .leading)
                    .padding(.horizontal, MFSpacing.comfortable)
                    .padding(.vertical, MFSpacing.compact)
                    .background(MFColor.sidebar, in: RoundedRectangle(cornerRadius: MFRadius.m))
                    .accessibilityLabel("Summary: \(item.summary)")
            }
        }
        .accessibilityElement(children: .contain)
    }

    private var line: some View {
        Rectangle().fill(MFColor.hairline).frame(height: ChatMetrics.hairlineWidth).accessibilityHidden(true)
    }
}

/// A scroll view that snapshots can render: off screen (`mfRendersStatically`)
/// the content is laid out in place and clipped, as `MFScroll` does.
struct HarnessScroll<Content: View>: View {
    let axes: Axis.Set
    let content: Content
    @Environment(\.mfRendersStatically) private var rendersStatically

    init(_ axes: Axis.Set = .vertical, @ViewBuilder content: () -> Content) {
        self.axes = axes
        self.content = content()
    }

    var body: some View {
        if rendersStatically {
            // Laid out in full from the top-leading corner and clipped, as a
            // scroll view at rest would show it.
            if axes.contains(.vertical) {
                content
                    .frame(maxWidth: .infinity, maxHeight: .infinity, alignment: .top)
                    .clipped()
            } else {
                content
                    .fixedSize(horizontal: true, vertical: false)
                    .frame(maxWidth: .infinity, alignment: .leading)
                    .clipped()
            }
        } else {
            ScrollView(axes) { content }
                .scrollBounceBehavior(.basedOnSize)
        }
    }
}
