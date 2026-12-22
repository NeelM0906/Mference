import MferenceDesign
import SwiftUI

/// The quiet readings under the composer (board 4): speed, prompt-cache reuse
/// and a context ring, each opening its own panel. Compact by default,
/// Detailed or Off in Settings › Chat (owner decision D3).
struct MetricsRow: View {
    let source: any ChatMetricsSource
    var style: MetricsRowStyle = MetricsRowStyle.defaultStyle
    /// Which panel starts open (snapshots).
    var openPanel: Panel?
    @State private var open: Panel?

    enum Panel: Hashable { case speed, cache, context }

    init(source: any ChatMetricsSource, style: MetricsRowStyle = MetricsRowStyle.defaultStyle, openPanel: Panel? = nil) {
        self.source = source
        self.style = style
        self.openPanel = openPanel
        _open = State(initialValue: openPanel)
    }

    var body: some View {
        let metrics = source.metrics
        if style != .off, metrics.speed != nil || metrics.cache != nil || metrics.context != nil {
            HStack(spacing: MFSpacing.xs) {
                Spacer(minLength: 0)
                if let speed = metrics.speed {
                    pill(.speed, systemImage: "gauge.with.dots.needle.33percent",
                         text: MetricsFormat.speedPill(speed, style: style),
                         label: "Speed, \(MetricsFormat.speedPill(speed, style: .detailed))") {
                        SpeedPanel(speed: speed)
                    }
                }
                if let cache = metrics.cache {
                    pill(.cache, systemImage: "cylinder.split.1x2",
                         text: MetricsFormat.cachePill(cache, style: style),
                         label: "Prompt cache, \(MetricsFormat.cachePill(cache, style: .detailed))") {
                        CachePanel(cache: cache)
                    }
                }
                if let context = metrics.context {
                    contextPill(context)
                }
            }
            .accessibilityElement(children: .contain)
            .accessibilityLabel("Chat metrics")
        }
    }

    private func pill<Content: View>(_ panel: Panel, systemImage: String, text: String, label: String,
                                     @ViewBuilder content: @escaping () -> Content) -> some View {
        Button {
            open = open == panel ? nil : panel
        } label: {
            HStack(spacing: MFSpacing.xs + 1) {
                Image(systemName: systemImage)
                    .font(MFFont.caption)
                    .accessibilityHidden(true)
                Text(text)
                    .font(MFFont.caption.monospacedDigit())
            }
            .foregroundStyle(MFColor.tertiary)
            .padding(.horizontal, MFSpacing.s)
            .frame(height: HarnessMetrics.metricHeight)
            .background(open == panel ? MFColor.fill : .clear, in: RoundedRectangle(cornerRadius: MFRadius.s))
            .contentShape(RoundedRectangle(cornerRadius: MFRadius.s))
        }
        .buttonStyle(.plain)
        .accessibilityLabel(label)
        .accessibilityHint("Shows the details")
        .popover(isPresented: binding(panel), arrowEdge: .top) {
            content()
                .frame(width: HarnessMetrics.metricPanelWidth)
                .padding(.horizontal, MFSpacing.l)
                .padding(.vertical, MFSpacing.comfortable)
        }
    }

    private func contextPill(_ context: ChatMetricsSnapshot.Context) -> some View {
        Button {
            open = open == .context ? nil : .context
        } label: {
            HStack(spacing: MFSpacing.xs + 1) {
                ContextRing(fraction: context.usedFraction)
                    .frame(width: HarnessMetrics.metricIcon, height: HarnessMetrics.metricIcon)
                Text(MetricsFormat.percent(context.usedFraction))
                    .font(MFFont.caption.monospacedDigit())
            }
            .foregroundStyle(MFColor.tertiary)
            .padding(.horizontal, MFSpacing.s)
            .frame(height: HarnessMetrics.metricHeight)
            .background(open == .context ? MFColor.fill : .clear, in: RoundedRectangle(cornerRadius: MFRadius.s))
            .contentShape(RoundedRectangle(cornerRadius: MFRadius.s))
        }
        .buttonStyle(.plain)
        .accessibilityLabel("\(MetricsFormat.percent(context.usedFraction)) of context used")
        .accessibilityValue(MetricsFormat.contextUsed(context) + " tokens")
        .accessibilityHint("Shows what fills the context")
        .popover(isPresented: binding(.context), arrowEdge: .top) {
            ContextPanel(context: context, canSummarize: source.canSummarizeNow) {
                open = nil
                source.summarizeNow()
            }
            .frame(width: HarnessMetrics.metricPanelWidth)
            .padding(.horizontal, MFSpacing.l)
            .padding(.vertical, MFSpacing.comfortable)
        }
    }

    private func binding(_ panel: Panel) -> Binding<Bool> {
        Binding(get: { open == panel }, set: { if !$0, open == panel { open = nil } })
    }
}

/// The ring in the context pill.
struct ContextRing: View {
    let fraction: Double

    var body: some View {
        ZStack {
            Circle().stroke(MFColor.hairline, lineWidth: HarnessMetrics.ringStroke)
            Circle()
                .trim(from: 0, to: min(1, max(0, fraction)))
                .stroke(MFColor.secondary, style: StrokeStyle(lineWidth: HarnessMetrics.ringStroke, lineCap: .butt))
                .rotationEffect(.degrees(-90))
        }
        .padding(HarnessMetrics.ringStroke / 2)
        .accessibilityHidden(true)
    }
}

// MARK: - Panels

/// A two-column list of readings (`dl` on the board).
private struct ReadingList: View {
    let rows: [(String, String)]

    var body: some View {
        Grid(alignment: .leading, horizontalSpacing: MFSpacing.m, verticalSpacing: MFSpacing.s) {
            ForEach(Array(rows.enumerated()), id: \.offset) { _, row in
                GridRow {
                    Text(row.0).foregroundStyle(MFColor.secondary)
                    Text(row.1)
                        .foregroundStyle(MFColor.ink)
                        .monospacedDigit()
                        .gridColumnAlignment(.trailing)
                        .frame(maxWidth: .infinity, alignment: .trailing)
                }
                .accessibilityElement(children: .combine)
            }
        }
        .font(MFFont.preview)
    }
}

private struct PanelHeader: View {
    let systemImage: String
    let title: String
    let detail: String?

    var body: some View {
        HStack(spacing: MFSpacing.snug) {
            Image(systemName: systemImage).accessibilityHidden(true)
            Text(title).font(MFFont.calloutSemibold)
            Spacer(minLength: MFSpacing.s)
            if let detail {
                Text(detail).font(MFFont.caption).foregroundStyle(MFColor.tertiary)
            }
        }
        .foregroundStyle(MFColor.ink)
        .accessibilityElement(children: .combine)
        .accessibilityAddTraits(.isHeader)
    }
}

private struct PanelDivider: View {
    var body: some View {
        Rectangle().fill(MFColor.hairlineFaint).frame(height: ChatMetrics.hairlineWidth)
    }
}

private struct PanelSubhead: View {
    let title: String

    var body: some View {
        Text(title.uppercased())
            .font(MFFont.sectionHeader)
            .tracking(MFFont.sectionHeaderTracking)
            .foregroundStyle(MFColor.tertiary)
            .accessibilityAddTraits(.isHeader)
    }
}

struct SpeedPanel: View {
    let speed: ChatMetricsSnapshot.Speed

    static func rows(_ speed: ChatMetricsSnapshot.Speed) -> [(String, String)] {
        var rows: [(String, String)] = []
        if let value = speed.firstTokenLast { rows.append(("First output, latest turn", MetricsFormat.duration(value))) }
        if let value = speed.firstTokenAverage { rows.append(("First output, average", MetricsFormat.duration(value))) }
        if let value = speed.readingTokensPerSecond { rows.append(("Reading the prompt", MetricsFormat.tokensPerSecond(value))) }
        rows.append(("Writing the answer", MetricsFormat.tokensPerSecond(speed.writingTokensPerSecond)))
        if let value = speed.modelTime { rows.append(("Model time", MetricsFormat.duration(value))) }
        if let value = speed.toolTime { rows.append(("Tool time", MetricsFormat.duration(value))) }
        // Only models with draft decoding report this.
        if let value = speed.draftAcceptance { rows.append(("Draft tokens accepted", MetricsFormat.percent(value))) }
        return rows
    }

    var body: some View {
        VStack(alignment: .leading, spacing: MFSpacing.compact) {
            PanelHeader(systemImage: "gauge.with.dots.needle.33percent", title: "Speed",
                        detail: "\(MetricsFormat.plural(speed.turns, "turn")) · \(MetricsFormat.plural(speed.steps, "step"))")
            PanelDivider()
            ReadingList(rows: Self.rows(speed))
            if speed.firstTokenLast != nil || speed.firstTokenAverage != nil {
                Text("First output can be text, reasoning or a tool call. The visible reply may come later.")
                    .font(MFFont.caption)
                    .foregroundStyle(MFColor.tertiary)
                    .fixedSize(horizontal: false, vertical: true)
            }
        }
        .accessibilityElement(children: .contain)
        .accessibilityLabel("Speed")
    }
}

struct CachePanel: View {
    let cache: ChatMetricsSnapshot.Cache

    var body: some View {
        VStack(alignment: .leading, spacing: MFSpacing.compact) {
            PanelHeader(systemImage: "cylinder.split.1x2", title: "Prompt cache",
                        detail: "\(MetricsFormat.percent(cache.reusedFraction)) reused")
            PanelDivider()
            PanelSubhead(title: cache.steps > 1 ? "Latest answer · \(cache.steps) steps" : "Latest answer")
            ReadingList(rows: [
                ("Prompt", MetricsFormat.count(cache.lastPrompt)),
                ("Reused from cache", MetricsFormat.count(cache.lastReused)),
                ("Read new", MetricsFormat.count(cache.lastReadNew)),
                ("Written", MetricsFormat.count(cache.lastWritten)),
            ])
            PanelSubhead(title: "Whole chat")
            ReadingList(rows: [
                ("Read", MetricsFormat.compactCount(cache.chatRead)),
                ("Reused", MetricsFormat.compactCount(cache.chatReused)),
            ])
            Text(cache.draftDecoding && cache.lastReused == 0
                ? "Draft decoding reads the full prompt each step. Earlier messages still provide context."
                : "Reuse counts matching prompt tokens across this answer’s steps. Changes to the prompt or unloading the model can require a fresh read.")
                .font(MFFont.caption)
                .foregroundStyle(MFColor.tertiary)
                .fixedSize(horizontal: false, vertical: true)
        }
        .accessibilityElement(children: .contain)
        .accessibilityLabel("Prompt cache")
    }
}

struct ContextPanel: View {
    let context: ChatMetricsSnapshot.Context
    let canSummarize: Bool
    let summarize: () -> Void

    /// The bar's parts, in order, with their tokens.
    static func parts(_ context: ChatMetricsSnapshot.Context) -> [(title: String, tokens: Int, color: Color)] {
        [("Instructions", context.instructions, MFColor.accentStrong),
         ("Tools", context.tools, MFColor.accent),
         ("Conversation", context.conversation, MFColor.accent.opacity(0.45)),
         ("Summaries", context.summaries, MFColor.preview)]
    }

    /// Each part's width in a bar `width` wide. Over a full window the parts
    /// share the bar, so it never runs past its edge.
    static func barWidths(_ context: ChatMetricsSnapshot.Context, width: Double) -> [Double] {
        let tokens = parts(context).map { max(0, $0.tokens) }
        let whole = tokens.reduce(0, +)
        // An unknown window (0) draws no bar, as its percent reads 0.
        guard context.window > 0, whole > 0, width > 0 else { return tokens.map { _ in 0 } }
        return tokens.map { width * context.usedFraction * Double($0) / Double(whole) }
    }

    var body: some View {
        let parts = Self.parts(context)
        VStack(alignment: .leading, spacing: MFSpacing.m) {
            HStack(alignment: .firstTextBaseline, spacing: MFSpacing.snug) {
                Text(MetricsFormat.percent(context.usedFraction)).font(MFFont.calloutSemibold)
                Text("of context used").font(MFFont.callout).foregroundStyle(MFColor.secondary)
                Spacer(minLength: MFSpacing.s)
                Text(MetricsFormat.contextUsed(context))
                    .font(MFFont.caption.monospacedDigit())
                    .foregroundStyle(MFColor.tertiary)
            }
            .foregroundStyle(MFColor.ink)
            .accessibilityElement(children: .combine)
            GeometryReader { proxy in
                let widths = Self.barWidths(context, width: proxy.size.width)
                HStack(spacing: 0) {
                    ForEach(Array(parts.enumerated()), id: \.offset) { index, part in
                        if widths[index] > 0 {
                            Rectangle()
                                .fill(part.color)
                                .frame(width: widths[index])
                        }
                    }
                    Spacer(minLength: 0)
                }
            }
            .frame(height: HarnessMetrics.contextBarHeight)
            .background(MFColor.fillSubtle)
            .clipShape(RoundedRectangle(cornerRadius: HarnessMetrics.contextBarHeight / 2))
            .accessibilityHidden(true)
            if context.measuredPrompt != nil {
                Text("Last request · measured prompt size, estimated breakdown")
                    .font(MFFont.caption).foregroundStyle(MFColor.secondary)
            }
            Grid(alignment: .leading, horizontalSpacing: MFSpacing.m, verticalSpacing: MFSpacing.s - 1) {
                ForEach(Array(parts.enumerated()), id: \.offset) { _, part in
                    GridRow {
                        HStack(spacing: MFSpacing.snug) {
                            RoundedRectangle(cornerRadius: MFSpacing.xxs)
                                .fill(part.color)
                                .frame(width: HarnessMetrics.swatch, height: HarnessMetrics.swatch)
                            Text(part.title).foregroundStyle(MFColor.secondary)
                        }
                        Text(MetricsFormat.estimate(MetricsFormat.compactCount(part.tokens), context.isEstimate || context.measuredPrompt != nil))
                            .foregroundStyle(MFColor.ink)
                            .monospacedDigit()
                            .frame(maxWidth: .infinity, alignment: .trailing)
                    }
                    .accessibilityElement(children: .combine)
                }
            }
            .font(MFFont.preview)
            PanelDivider()
            HStack(spacing: MFSpacing.compact) {
                Text(context.summarizeAt >= 1
                     ? "Long text chats can expand when memory allows. Older messages may be summarized to fit."
                     : "Mference tries to summarize older messages near \(MetricsFormat.percent(context.summarizeAt)). The full chat stays here.")
                    .font(MFFont.caption)
                    .foregroundStyle(MFColor.tertiary)
                    .fixedSize(horizontal: false, vertical: true)
                Spacer(minLength: 0)
                Button("Summarize now", action: summarize)
                    .buttonStyle(.mfSecondary)
                    .disabled(!canSummarize)
                    .accessibilityHint("Replaces the oldest messages the model reads with one summary")
            }
        }
        .accessibilityElement(children: .contain)
        .accessibilityLabel("Context")
    }
}
