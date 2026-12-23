import MferenceAppCore
import MferenceDesign
import SwiftUI

/// Stays inside Find's nonactivating panel, which hides when another window takes focus.
struct PricingReviewView: View {
    @Bindable var model: PricingFlow
    let back: () -> Void

    @FocusState private var focus: Field?
    @State private var inspected: PricingSource.Kind?
    @State private var pending: Change?

    private enum Field: Hashable { case source(PricingSource.Kind), decision(PricingSource.Kind), draft, keep }
    enum Change: Equatable {
        case toggle(PricingSource), revoke(PricingSource), choose(PricingSource)
        case reopen, forget, save, cancel, restore
    }

    var showingArchive: Bool { !model.savedSources.isEmpty }
    var citations: [PricingSource] { showingArchive ? model.savedSources : model.review }

    var comparisonPrompt: String {
        if model.sources.count < PricingSource.Kind.allCases.count {
            return "Comparison needs both the meeting and the pricing sheet. At least one is unavailable."
        }
        if let invalid = model.sources.first(where: { ($0.cents ?? -1) < 0 }) {
            return "\(invalid.title) has no readable price per seat."
        }
        if model.canCompare { return "Both sources selected. Press ⌃⌘Return to compare prices." }
        if model.selected.count == model.sources.count { return "An excerpt or its source details are incomplete." }
        return "Include the meeting and pricing sheet to compare the two amounts."
    }

    func requiresConfirmation(for change: Change) -> Bool {
        switch change {
        case .forget: true
        case .save: model.hasSavedDraft && !model.isSaved
        default: model.hasEdits
        }
    }

    var body: some View {
        VStack(spacing: 0) {
            if let pending {
                confirmation(pending)
            } else {
                HStack(spacing: MFSpacing.s) {
                    Button("Find", systemImage: "chevron.left", action: back)
                        .buttonStyle(.mfQuiet)
                        .keyboardShortcut(.cancelAction)
                        .accessibilityLabel("Back to Find")
                    Text("Cedar pricing").font(MFFont.headline).accessibilityAddTraits(.isHeader)
                    Spacer(minLength: 0)
                    MFChip("Scripted example", tone: .preview)
                }
                .padding(MFSpacing.m)
            }
            Divider()
            GeometryReader { geometry in
                let wide = geometry.size.width >= FindMetrics.previewWidth * 2
                let layout = wide
                    ? AnyLayout(HStackLayout(alignment: .top, spacing: MFSpacing.xl))
                    : AnyLayout(VStackLayout(alignment: .leading, spacing: MFSpacing.xl))
                MFScroll {
                    layout {
                        sources.frame(width: wide ? FindMetrics.previewWidth : nil)
                        review.frame(maxWidth: .infinity, alignment: .leading)
                    }
                    .padding(MFSpacing.roomy)
                }
            }
            .disabled(pending != nil)
        }
        .font(MFFont.body)
        .foregroundStyle(MFColor.ink)
        .background(MFColor.surface)
        .onAppear { focus = model.sources.first.map { .source($0.id) } }
    }

    private var sources: some View {
        VStack(alignment: .leading, spacing: MFSpacing.m) {
            Text(model.sources.count == 2 ? "Choose both sources" : "Available sources")
                .font(MFFont.sectionTitle).accessibilityAddTraits(.isHeader)
            Text(model.isPrivate
                 ? "Private example. Your edits disappear when you leave this panel."
                 : "Fictional excerpts. Nothing leaves your Mac.")
                .font(MFFont.callout).foregroundStyle(MFColor.secondary)
            ForEach(model.sources) { source in
                let selected = model.selected.contains(source)
                let meeting = source.id == .meeting
                VStack(alignment: .leading, spacing: MFSpacing.s) {
                    HStack {
                        Label(source.title, systemImage: meeting ? "waveform" : "tablecells")
                            .font(MFFont.rowTitle)
                        Spacer(minLength: 0)
                        MFKeycap(meeting ? "⌃⌘1" : "⌃⌘2")
                    }
                    Text("\(source.date) · \(source.locator)").font(MFFont.caption).foregroundStyle(MFColor.secondary)
                    Text(verbatim: source.quote).textSelection(.enabled)
                    HStack {
                        Button(selected ? "Remove" : "Include", systemImage: selected ? "checkmark.circle.fill" : "plus") {
                            request(.toggle(source))
                        }
                        .buttonStyle(.mfSecondary)
                        .focused($focus, equals: .source(source.id))
                        .keyboardShortcut(meeting ? "1" : "2", modifiers: [.control, .command])
                        .accessibilityLabel(selected ? "Remove \(source.title)" : "Include \(source.title)")
                        .accessibilityAddTraits(selected ? .isSelected : [])
                        Spacer(minLength: 0)
                        Button("Revoke access") { request(.revoke(source)) }
                            .buttonStyle(.mfQuiet)
                            .accessibilityLabel("Simulate revoking access to \(source.title)")
                    }
                }
                .padding(MFSpacing.m)
                .background(selected ? MFColor.accentFillFaint : MFColor.canvas, in: RoundedRectangle(cornerRadius: MFRadius.m))
            }
            if model.canRestore {
                Button("Restore example access") { request(.restore) }.buttonStyle(.mfSecondary)
            }
            if !model.isPrivate && model.hasSavedDraft {
                Divider()
                Text("This Mac keeps the saved draft and its excerpts until you forget them.")
                    .font(MFFont.caption).foregroundStyle(MFColor.secondary)
                HStack {
                    Button("Reopen draft") { request(.reopen) }.buttonStyle(.mfSecondary)
                    Button("Forget draft…") { request(.forget) }.buttonStyle(.mfQuiet)
                }
            }
        }
    }

    private var review: some View {
        VStack(alignment: .leading, spacing: MFSpacing.s) {
            Text("What changed since the meeting? Draft a reply for the team.")
                .font(MFFont.title).accessibilityAddTraits(.isHeader)
            if let message = model.message {
                Text(message).font(MFFont.calloutEmphasis).foregroundStyle(MFColor.preview)
            }
            if citations.isEmpty {
                Text(comparisonPrompt)
                    .font(MFFont.callout).foregroundStyle(MFColor.secondary)
                Button("Compare prices") {
                    model.compare()
                    if let first = model.review.first { focus = .decision(first.id) }
                }
                .buttonStyle(.mfPrimary)
                .keyboardShortcut(.return, modifiers: [.control, .command])
                .disabled(!model.canCompare)
            } else {
                if showingArchive {
                    Text("Saved excerpts · Read only").font(MFFont.headline)
                } else {
                    if let change = model.priceChange { Text(change).font(MFFont.bodyEmphasis) }
                    if model.review.contains(where: { $0.id == .row && $0.effectiveDate == nil }) {
                        Text("The sheet has no valid effective date.").foregroundStyle(MFColor.preview)
                    }
                    Text("Which price should govern?").font(MFFont.headline)
                }
                ForEach(citations) { citation($0) }
                if showingArchive || model.choice != nil { draft }
            }
            if !model.selected.isEmpty || showingArchive {
                Button("Start over") { request(.cancel) }.buttonStyle(.mfQuiet)
            }
        }
    }

    private func citation(_ source: PricingSource) -> some View {
        let expanded = inspected == source.id
        let chosen = model.choice == source.id
        return VStack(alignment: .leading, spacing: MFSpacing.snug) {
            HStack(spacing: MFSpacing.s) {
                Button {
                    inspected = expanded ? nil : source.id
                } label: {
                    VStack(alignment: .leading, spacing: MFSpacing.xxs) {
                        Label("\(source.amount) per seat", systemImage: expanded ? "chevron.down" : "chevron.right")
                            .font(MFFont.bodyEmphasis).foregroundStyle(MFColor.accent)
                        Text("\(source.title) · \(source.date)").font(MFFont.caption)
                    }
                }
                .buttonStyle(.plain)
                .focused($focus, equals: .decision(source.id))
                .accessibilityLabel("\(expanded ? "Hide" : "Inspect") \(showingArchive ? "saved " : "")\(source.title), \(source.date), \(source.locator), \(source.amount) per seat")
                Spacer(minLength: 0)
                if !showingArchive {
                    Button(chosen ? "Selected" : "Use price") { request(.choose(source)) }
                        .buttonStyle(.mfSecondary)
                        .keyboardShortcut(source.id == .meeting ? "1" : "2", modifiers: [.command, .shift])
                        .help(source.id == .meeting ? "Use meeting price (⇧⌘1)" : "Use sheet price (⇧⌘2)")
                        .disabled(chosen)
                        .accessibilityLabel("Use \(source.amount) from \(source.title)")
                        .accessibilityAddTraits(chosen ? .isSelected : [])
                }
            }
            if expanded {
                Text("\(source.locator) · \(source.permission)")
                    .font(MFFont.caption).foregroundStyle(MFColor.secondary)
                Text(verbatim: source.quote).textSelection(.enabled)
            }
        }
    }

    private var draft: some View {
        VStack(alignment: .leading, spacing: MFSpacing.s) {
            Divider()
            HStack {
                Text("Unsent reply").font(MFFont.headline).accessibilityAddTraits(.isHeader)
                Spacer()
                if !showingArchive && !model.isPrivate {
                    Button(model.isSaved ? "Saved locally" : "Save locally") { request(.save) }
                        .buttonStyle(.mfPrimary)
                        .keyboardShortcut("s", modifiers: .command)
                        .disabled(!model.canSave || model.isSaved)
                }
            }
            if showingArchive {
                Text(verbatim: model.body).textSelection(.enabled)
            } else {
                TextEditor(text: $model.body)
                    .scrollContentBackground(.hidden)
                    .focused($focus, equals: .draft)
                    .accessibilityLabel("Edit unsent reply")
                    .frame(height: FindMetrics.searchHeight * 3)
                    .padding(MFSpacing.s)
                    .background(MFColor.canvas, in: RoundedRectangle(cornerRadius: MFRadius.s))
            }
            if let warning = model.priceWarning {
                Text(warning).font(MFFont.calloutEmphasis).foregroundStyle(MFColor.preview)
            } else {
                Text("Edits are unverified. Check the amounts against the excerpts.")
                    .font(MFFont.caption).foregroundStyle(MFColor.secondary)
            }
        }
    }

    private func confirmation(_ change: Change) -> some View {
        VStack(alignment: .leading, spacing: MFSpacing.s) {
            switch change {
            case .forget: Text("Delete the saved draft and excerpts and discard any edits?")
            case .save: Text("Replace the saved draft and excerpts with this version?")
            default: Text("Discard your unsaved edits?")
            }
            HStack {
                Button("Cancel") {
                    pending = nil
                    if model.choice != nil { focus = .draft }
                }
                .buttonStyle(.mfSecondary).keyboardShortcut(.cancelAction).focused($focus, equals: .keep)
                Button(change == .forget ? "Delete" : change == .save ? "Replace" : "Discard edits") {
                    pending = nil
                    perform(change)
                }
                .buttonStyle(.mfPrimary)
            }
        }
        .frame(maxWidth: .infinity, alignment: .leading)
        .padding(MFSpacing.m)
        .onAppear { focus = .keep }
    }

    private func request(_ change: Change) {
        if requiresConfirmation(for: change) { pending = change } else { perform(change) }
    }

    private func perform(_ change: Change) {
        inspected = nil
        switch change {
        case .toggle(let source): model.toggle(source)
        case .choose(let source):
            model.choose(source)
            focus = .draft
        case .revoke(let source): model.revoke(source)
        case .restore: model.restore()
        case .cancel: model.cancel()
        case .save: model.save()
        case .forget: model.forget()
        case .reopen: model.reopen()
        }
    }
}
