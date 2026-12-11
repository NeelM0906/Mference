import AppKit
import Charts
import MferenceAppCore
import MferenceDesign
import SwiftUI

/// Settings › Usage (owner-approved design, 2026-12-10): tokens processed
/// on this Mac by every model, over a range. Numbers only; nothing that was
/// asked or answered is kept (`UsageLog`).
struct UsageSettingsSection: View {
    static let title = "Usage"
    static let subtitle = "Tokens processed on this Mac, by every model. Counted here and never sent anywhere."
    static let footnote = "Only counts are kept: model, time and token numbers. Never what was asked or answered. Private chats count too."

    /// Nil: this build keeps no counts yet.
    let usage: UsageLog?
    var now: () -> Date = { .now }
    var calendar: Calendar = .current

    @State private var range: UsageRange = .days30
    @State private var grouping: Grouping = .model
    @State private var confirmsReset = false

    enum Grouping: String, CaseIterable, Identifiable {
        case model = "Model", day = "Day"
        var id: String { rawValue }
    }

    var body: some View {
        let report = usage?.report(range, now: now(), calendar: calendar) ?? UsageReport(range: range)
        let colors = UsageSeries(report)
        VStack(alignment: .leading, spacing: UsageMetrics.blockSpacing) {
            header
            if report.hasRows {
                HStack(alignment: .top, spacing: MFSpacing.xxl) {
                    summary(report, colors: colors)
                        .frame(width: UsageMetrics.summaryWidth, alignment: .leading)
                    chartCard(report, colors: colors)
                }
                totalsRow(report.totals)
                typeBar(report.totals)
                table(report, colors: colors)
            } else {
                emptyState
            }
            footer(report)
        }
        .confirmationDialog("Reset usage?", isPresented: $confirmsReset) {
            Button("Reset", role: .destructive) { usage?.reset() }
            Button("Keep", role: .cancel) {}
        } message: {
            Text("Mference forgets every count on this Mac. Your chats stay as they are. This can't be undone.")
        }
    }

    // MARK: Header

    private var header: some View {
        HStack(alignment: .bottom, spacing: MFSpacing.l) {
            VStack(alignment: .leading, spacing: MFSpacing.xs) {
                Text(Self.title)
                    .font(MFFont.sectionTitle)
                    .foregroundStyle(MFColor.ink)
                    .accessibilityAddTraits(.isHeader)
                Text(Self.subtitle)
                    .font(MFFont.callout)
                    .foregroundStyle(MFColor.secondary)
                    .fixedSize(horizontal: false, vertical: true)
            }
            Spacer(minLength: MFSpacing.l)
            UsageSegments(label: "Time range", options: UsageRange.allCases.map { ($0, $0.title) },
                          selection: $range)
        }
    }

    // MARK: Total and models

    private func summary(_ report: UsageReport, colors: UsageSeries) -> some View {
        VStack(alignment: .leading, spacing: 0) {
            Text(UsageFormat.tokens(report.totals.processed))
                .font(MFFont.largeTitle)
                .monospacedDigit()
                .foregroundStyle(MFColor.ink)
            Text(Self.caption(report))
                .font(MFFont.callout)
                .foregroundStyle(MFColor.secondary)
                .padding(.top, MFSpacing.xs)
                .fixedSize(horizontal: false, vertical: true)
            VStack(spacing: 0) {
                ForEach(report.models) { model in
                    VStack(spacing: 0) {
                        Rectangle().fill(MFColor.hairline).frame(height: MFLayout.hairline)
                        HStack(spacing: MFSpacing.m) {
                            UsageDot(color: colors.color(for: model.model))
                            VStack(alignment: .leading, spacing: MFSpacing.xxs) {
                                Text(model.model.shortName)
                                    .font(MFFont.rowTitle)
                                    .foregroundStyle(MFColor.ink)
                                Text(Self.modelLine(model))
                                    .font(MFFont.caption)
                                    .foregroundStyle(MFColor.secondary)
                            }
                            Spacer(minLength: MFSpacing.s)
                            Text(UsageFormat.tokens(model.reportsTokens ? model.processed : nil))
                                .font(MFFont.bodyEmphasis)
                                .monospacedDigit()
                                .foregroundStyle(MFColor.ink)
                        }
                        .padding(.vertical, MFSpacing.m)
                    }
                    .accessibilityElement(children: .combine)
                }
            }
            .padding(.top, MFSpacing.l)
        }
    }

    /// "tokens in the last 30 days · 348 answers in 52 chats".
    static func caption(_ report: UsageReport) -> String {
        let answers = report.answers == 1 ? "1 answer" : "\(report.answers) answers"
        let chats = report.chats == 1 ? "1 chat" : "\(report.chats) chats"
        return "tokens \(report.range.phrase) · \(answers) in \(chats)"
    }

    /// "57% of tokens · 212 answers"; Apple's model counts answers only.
    static func modelLine(_ model: ModelUsage) -> String {
        let answers = model.answers == 1 ? "1 answer" : "\(model.answers) answers"
        guard model.reportsTokens else { return "No token counts · \(answers)" }
        return "\(UsageFormat.percent(model.share)) of tokens · \(answers)"
    }

    // MARK: Chart

    private func chartCard(_ report: UsageReport, colors: UsageSeries) -> some View {
        VStack(alignment: .leading, spacing: MFSpacing.comfortable) {
            HStack(alignment: .firstTextBaseline) {
                Text(report.range == .hours24 ? "Tokens processed by the hour" : "Daily tokens processed")
                    .font(MFFont.headline)
                    .foregroundStyle(MFColor.ink)
                Spacer()
                if let peak = report.peak {
                    Text("peak \(UsageFormat.tokens(peak.processed)) \(Self.pointLabel(peak.start, range: report.range, calendar: calendar))")
                        .font(MFFont.caption)
                        .foregroundStyle(MFColor.tertiary)
                }
            }
            UsageChart(report: report, colors: colors, calendar: calendar)
                .frame(height: UsageMetrics.chartHeight)
        }
        .padding(.horizontal, MFSpacing.roomy)
        .padding(.vertical, MFSpacing.roomy)
        .frame(maxWidth: .infinity, alignment: .leading)
        .overlay(RoundedRectangle(cornerRadius: MFRadius.l).strokeBorder(MFColor.hairline, lineWidth: MFLayout.hairline))
    }

    /// "on 19 Nov", or "at 14:00" by the hour.
    static func pointLabel(_ date: Date, range: UsageRange, calendar: Calendar) -> String {
        let formatter = DateFormatter()
        formatter.calendar = calendar
        formatter.timeZone = calendar.timeZone
        if range == .hours24 {
            formatter.setLocalizedDateFormatFromTemplate("jm")
            return "at \(formatter.string(from: date))"
        }
        formatter.setLocalizedDateFormatFromTemplate("dMMM")
        return "on \(formatter.string(from: date))"
    }

    // MARK: Totals

    private func totalsRow(_ totals: UsageTotals) -> some View {
        let reusedNote = totals.reusedShare.map { "\(UsageFormat.percent($0)) of prompts, not read again" }
            ?? "not read again"
        let cells: [(String, Int, String)] = [
            ("Processed", totals.processed, "every token in and out"),
            ("Reused from memory", totals.reused, reusedNote),
            ("Read fresh", totals.readFresh, "new prompt text"),
            ("Written", totals.written, "answers and thinking"),
        ]
        return HStack(spacing: 0) {
            ForEach(Array(cells.enumerated()), id: \.offset) { index, cell in
                if index > 0 { Rectangle().fill(MFColor.hairline).frame(width: MFLayout.hairline) }
                VStack(alignment: .leading, spacing: MFSpacing.xs) {
                    Text(cell.0).font(MFFont.callout).foregroundStyle(MFColor.secondary)
                    Text(UsageFormat.tokens(cell.1))
                        .font(MFFont.title)
                        .monospacedDigit()
                        .foregroundStyle(MFColor.ink)
                    Text(cell.2).font(MFFont.caption).foregroundStyle(MFColor.tertiary)
                }
                .padding(.horizontal, MFSpacing.roomy)
                .padding(.vertical, UsageMetrics.cellPadding)
                .frame(maxWidth: .infinity, alignment: .leading)
                .accessibilityElement(children: .combine)
            }
        }
        .fixedSize(horizontal: false, vertical: true)
        .overlay(RoundedRectangle(cornerRadius: MFRadius.l).strokeBorder(MFColor.hairline, lineWidth: MFLayout.hairline))
        .accessibilityElement(children: .contain)
        .accessibilityLabel("Totals")
    }

    // MARK: Tokens by type

    static let typeColors: [Color] = [MFColor.toggleOff, MFColor.secondary, MFColor.accent, MFColor.accent.opacity(0.4)]

    private func typeBar(_ totals: UsageTotals) -> some View {
        let parts: [(String, Int)] = [("Reused", totals.reused), ("Read fresh", totals.readFresh),
                                      ("Answer", totals.answer), ("Thinking", totals.thinking)]
        let sum = max(1, totals.processed)
        return VStack(alignment: .leading, spacing: MFSpacing.m) {
            Text("Tokens by type")
                .font(MFFont.headline)
                .foregroundStyle(MFColor.ink)
                .accessibilityAddTraits(.isHeader)
            GeometryReader { proxy in
                let gaps = CGFloat(parts.filter { $0.1 > 0 }.count - 1) * MFSpacing.xxs
                HStack(spacing: MFSpacing.xxs) {
                    ForEach(Array(parts.enumerated()), id: \.offset) { index, part in
                        if part.1 > 0 {
                            Rectangle()
                                .fill(Self.typeColors[index])
                                .frame(width: max(0, proxy.size.width - max(0, gaps)) * CGFloat(part.1) / CGFloat(sum))
                        }
                    }
                }
            }
            .frame(height: UsageMetrics.typeBarHeight)
            .clipShape(RoundedRectangle(cornerRadius: MFRadius.xs))
            .accessibilityHidden(true)
            HStack(spacing: MFSpacing.roomy) {
                ForEach(Array(parts.enumerated()), id: \.offset) { index, part in
                    HStack(spacing: MFSpacing.s) {
                        RoundedRectangle(cornerRadius: MFLineSpacing.tight)
                            .fill(Self.typeColors[index])
                            .frame(width: UsageMetrics.dot, height: UsageMetrics.dot)
                            .accessibilityHidden(true)
                        Text(part.0).font(MFFont.callout).foregroundStyle(MFColor.secondary)
                        Text(UsageFormat.tokens(part.1))
                            .font(MFFont.calloutSemibold)
                            .monospacedDigit()
                            .foregroundStyle(MFColor.ink)
                    }
                    .accessibilityElement(children: .combine)
                }
            }
        }
    }

    // MARK: Table

    private func table(_ report: UsageReport, colors: UsageSeries) -> some View {
        VStack(alignment: .leading, spacing: MFSpacing.m) {
            HStack {
                Text(grouping == .model ? "By model" : "By day")
                    .font(MFFont.headline)
                    .foregroundStyle(MFColor.ink)
                    .accessibilityAddTraits(.isHeader)
                Spacer()
                UsageSegments(label: "Group by", options: Grouping.allCases.map { ($0, $0.rawValue) },
                              selection: $grouping)
            }
            Grid(alignment: .trailing, horizontalSpacing: MFSpacing.l, verticalSpacing: 0) {
                GridRow {
                    Text(grouping == .model ? "Model" : "Day")
                        .frame(maxWidth: .infinity, alignment: .leading)
                        .gridColumnAlignment(.leading)
                    Text("Answers")
                    Text("Read")
                    Text("Reused")
                    Text("Written")
                    Text("Avg writing speed")
                }
                .font(MFFont.calloutSemibold)
                .foregroundStyle(MFColor.secondary)
                .padding(.vertical, MFSpacing.compact)
                rule(strong: true)
                switch grouping {
                case .model:
                    ForEach(report.models) { model in
                        row(leading: AnyView(HStack(spacing: MFSpacing.compact) {
                                UsageDot(color: colors.color(for: model.model), size: UsageMetrics.smallDot)
                                Text(model.model.shortName)
                            }),
                            answers: model.answers, totals: model.totals, tokens: model.reportsTokens,
                            speed: model.writingSpeed)
                        rule(strong: false)
                    }
                case .day:
                    ForEach(report.dayRows) { day in
                        row(leading: AnyView(Text(Self.dayLabel(day.day, calendar: calendar))),
                            answers: day.answers, totals: day.totals, tokens: day.reportsTokens,
                            speed: day.writingSpeed)
                        rule(strong: false)
                    }
                }
                GridRow {
                    Text(grouping == .model ? "All models" : "All days").gridColumnAlignment(.leading)
                    Text("\(report.answers)")
                    Text(UsageFormat.tokens(report.totals.read))
                    Text(UsageFormat.percent(report.totals.reusedShare))
                    Text(UsageFormat.tokens(report.totals.written))
                    Text("")
                }
                .font(MFFont.bodyEmphasis)
                .monospacedDigit()
                .foregroundStyle(MFColor.ink)
                .padding(.vertical, MFSpacing.m)
            }
            .accessibilityElement(children: .contain)
            .accessibilityLabel(grouping == .model ? "By model" : "By day")
        }
    }

    private func row(leading: AnyView, answers: Int, totals: UsageTotals, tokens: Bool, speed: Double?) -> some View {
        GridRow {
            leading
                .font(MFFont.rowTitle)
                .gridColumnAlignment(.leading)
            Text("\(answers)")
            Text(UsageFormat.tokens(tokens ? totals.read : nil))
            Text(tokens ? UsageFormat.percent(totals.reusedShare) : "—")
            Text(UsageFormat.tokens(tokens ? totals.written : nil))
            Text(UsageFormat.speed(speed))
        }
        .font(MFFont.body)
        .monospacedDigit()
        .foregroundStyle(MFColor.ink)
        .padding(.vertical, MFSpacing.m)
        .accessibilityElement(children: .combine)
    }

    private func rule(strong: Bool) -> some View {
        Rectangle()
            .fill(strong ? MFColor.hairlineStrong : MFColor.hairlineFaint)
            .frame(height: MFLayout.hairline)
            .gridCellUnsizedAxes(.horizontal)
    }

    static func dayLabel(_ day: Date, calendar: Calendar) -> String {
        let formatter = DateFormatter()
        formatter.calendar = calendar
        formatter.timeZone = calendar.timeZone
        formatter.setLocalizedDateFormatFromTemplate("EEEdMMM")
        return formatter.string(from: day)
    }

    // MARK: Empty state and footer

    private var emptyState: some View {
        MFCard {
            MFListRow("Nothing counted yet",
                      subtitle: "Once a model answers on this Mac, you'll see here how many tokens it read and wrote.")
        }
        .accessibilityElement(children: .combine)
    }

    private func footer(_ report: UsageReport) -> some View {
        HStack(spacing: MFSpacing.m) {
            Text(Self.footnote)
                .font(MFFont.callout)
                .foregroundStyle(MFColor.secondary)
                .fixedSize(horizontal: false, vertical: true)
            Spacer(minLength: MFSpacing.l)
            Button("Export CSV") { export() }
                .buttonStyle(.mfSecondary)
                .disabled(!report.hasRows)
            Button { confirmsReset = true } label: {
                Text("Reset usage…").foregroundStyle((usage?.isEmpty ?? true) ? MFColor.tertiary : MFColor.danger)
            }
            .buttonStyle(.mfSecondary)
            .disabled(usage?.isEmpty ?? true)
        }
    }

    private func export() {
        guard let usage else { return }
        let csv = usage.csv(range, now: now(), calendar: calendar)
        let panel = NSSavePanel()
        panel.nameFieldStringValue = "Mference usage.csv"
        panel.allowedContentTypes = [.commaSeparatedText]
        guard panel.runModal() == .OK, let url = panel.url else { return }
        try? Data(csv.utf8).write(to: url, options: .atomic)
    }
}

/// The models' colors, by rank in the report, from the design tokens.
struct UsageSeries {
    static let palette: [Color] = [MFColor.accent, MFColor.preview, MFColor.success,
                                   MFColor.secondary, MFColor.accentStrong, MFColor.tertiary]
    /// A model without token counts (Apple's) has a quiet dot and no line.
    static let noTokens = MFColor.toggleOff
    let order: [AppModel]

    init(_ report: UsageReport) {
        order = report.models.filter(\.reportsTokens).map(\.model)
    }

    func color(for model: AppModel) -> Color {
        guard let index = order.firstIndex(of: model) else { return Self.noTokens }
        return Self.palette[index % Self.palette.count]
    }
}

/// The chart: each model's tokens per day (or hour), stacked.
struct UsageChart: View {
    let report: UsageReport
    let colors: UsageSeries
    let calendar: Calendar

    struct Point: Identifiable {
        let model: AppModel
        let start: Date
        let low: Int
        let high: Int
        var id: String { "\(model.modelID)-\(start.timeIntervalSince1970)" }
    }

    /// Stacked bands, the largest model at the bottom.
    var points: [Point] {
        let models = report.models.filter(\.reportsTokens).map(\.model)
        return report.days.flatMap { bucket in
            var low = 0
            return models.map { model in
                let high = low + (bucket.byModel[model] ?? 0)
                defer { low = high }
                return Point(model: model, start: bucket.start, low: low, high: high)
            }
        }
    }

    var body: some View {
        let points = self.points
        let ticks = Self.ticks(report.days.map(\.start))
        Chart(points) { point in
            AreaMark(x: .value("Day", point.start),
                     yStart: .value("From", point.low),
                     yEnd: .value("Tokens", point.high),
                     series: .value("Model", point.model.shortName))
                .foregroundStyle(colors.color(for: point.model).opacity(0.14))
                .interpolationMethod(.linear)
            LineMark(x: .value("Day", point.start),
                     y: .value("Tokens", point.high),
                     series: .value("Model", point.model.shortName))
                .foregroundStyle(colors.color(for: point.model))
                .lineStyle(StrokeStyle(lineWidth: UsageMetrics.lineWidth, lineJoin: .round))
                .interpolationMethod(.linear)
        }
        .chartLegend(.hidden)
        .chartYAxis {
            AxisMarks(values: .automatic(desiredCount: 3)) { _ in
                AxisGridLine().foregroundStyle(MFColor.hairlineFaint)
            }
        }
        .chartXAxis {
            AxisMarks(values: ticks) { value in
                // The first label starts at the left edge and the last ends
                // at the right one, as drawn.
                AxisValueLabel(anchor: value.index == 0 ? .topLeading
                               : value.index == ticks.count - 1 ? .topTrailing : .top) {
                    if let date = value.as(Date.self) {
                        Text(label(date))
                            .font(MFFont.caption)
                            .foregroundStyle(MFColor.tertiary)
                    }
                }
            }
        }
        .accessibilityElement()
        .accessibilityLabel(report.range == .hours24
            ? "Tokens processed on this Mac by the hour over the last 24 hours, stacked by model"
            : "Daily tokens processed on this Mac \(report.range.phrase), stacked by model")
    }

    /// The first, middle and last points.
    static func ticks(_ dates: [Date]) -> [Date] {
        guard let first = dates.first, let last = dates.last else { return [] }
        let middle = dates[dates.count / 2]
        return Array(NSOrderedSet(array: [first, middle, last])) as? [Date] ?? [first, last]
    }

    private func label(_ date: Date) -> String {
        let formatter = DateFormatter()
        formatter.calendar = calendar
        formatter.timeZone = calendar.timeZone
        formatter.setLocalizedDateFormatFromTemplate(report.range == .hours24 ? "j" : "dMMM")
        return formatter.string(from: date)
    }
}

/// A row of choices on a quiet track, the chosen one raised (the design's
/// range and Model/Day controls).
struct UsageSegments<Value: Hashable>: View {
    let label: String
    let options: [(Value, String)]
    @Binding var selection: Value

    var body: some View {
        HStack(spacing: MFSpacing.xxs) {
            ForEach(Array(options.enumerated()), id: \.offset) { _, option in
                let chosen = option.0 == selection
                Button { selection = option.0 } label: {
                    Text(option.1)
                        .font(chosen ? MFFont.calloutSemibold : MFFont.calloutEmphasis)
                        .foregroundStyle(chosen ? MFColor.ink : MFColor.secondary)
                        .padding(.horizontal, MFSpacing.comfortable)
                        .padding(.vertical, MFSpacing.snug)
                        .background {
                            if chosen {
                                RoundedRectangle(cornerRadius: MFRadius.s)
                                    .fill(MFColor.surface)
                                    .shadow(color: MFColor.ink.opacity(0.08), radius: 1, y: 1)
                            }
                        }
                        .contentShape(Rectangle())
                }
                .buttonStyle(.plain)
                .accessibilityAddTraits(chosen ? .isSelected : [])
            }
        }
        .padding(MFSpacing.xxs)
        .background(RoundedRectangle(cornerRadius: MFRadius.m).fill(MFColor.fill))
        .fixedSize()
        .accessibilityElement(children: .contain)
        .accessibilityLabel(label)
    }
}

struct UsageDot: View {
    let color: Color
    var size: CGFloat = UsageMetrics.dot

    var body: some View {
        Circle().fill(color).frame(width: size, height: size).accessibilityHidden(true)
    }
}

enum UsageMetrics {
    static let blockSpacing: CGFloat = 28
    static let summaryWidth: CGFloat = 300
    static let chartHeight: CGFloat = 200
    static let cellPadding: CGFloat = 18
    static let typeBarHeight: CGFloat = 12
    static let dot: CGFloat = 10
    static let smallDot: CGFloat = 8
    static let lineWidth: CGFloat = 1.6
}
