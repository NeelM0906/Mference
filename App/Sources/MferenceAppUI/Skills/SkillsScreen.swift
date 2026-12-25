import MferenceDesign
import SwiftUI
import UniformTypeIdentifiers

/// Skills: the list on the left, everything about the chosen one on the
/// right. A skill the person added can only be turned on from the right,
/// beside its instructions.
public struct SkillsScreen: View {
    let page: any SkillsPage
    @State private var selected: SkillRow.ID?
    @State private var failure: SkillAddFailure?
    @State private var choosesFolder = false
    @State private var isTargeted = false

    public init(page: any SkillsPage, selected: SkillRow.ID? = nil, failure: SkillAddFailure? = nil) {
        self.page = page
        _selected = State(initialValue: selected)
        _failure = State(initialValue: failure)
    }

    public var body: some View {
        SkillsSplit(item: failure == nil ? shown : nil) { list } detail: { detail }
            .overlay {
                if isTargeted {
                    Rectangle().strokeBorder(MFColor.accent, lineWidth: MFLayout.strokeEmphasis).allowsHitTesting(false)
                }
            }
            .dropDestination(for: URL.self) { urls, _ in
                guard urls.count == 1, urls[0].isFileURL else { return false }
                add(urls[0])
                return true
            } isTargeted: { isTargeted = $0 }
            .fileImporter(isPresented: $choosesFolder, allowedContentTypes: [.folder]) { result in
                if case .success(let folder) = result { add(folder) }
            }
            .task {
                hold()
                await page.refresh()
                hold()
            }
    }

    private func add(_ folder: URL) {
        Task {
            switch await page.add(folder) {
            case .success(let id): (selected, failure) = (id, nil)
            case .failure(let error): failure = SkillAddFailure(folder: folder.lastPathComponent, reasons: error.reasons)
            }
        }
    }

    // MARK: List

    private var list: some View {
        VStack(alignment: .leading, spacing: MFSpacing.l) {
            HStack(spacing: MFSpacing.m) {
                Text("Skills")
                    .font(MFFont.largeTitle)
                    .foregroundStyle(MFColor.ink)
                    .accessibilityAddTraits(.isHeader)
                Spacer(minLength: 0)
                Button { choosesFolder = true } label: { Label("Add a skill…", systemImage: "plus") }
                    .buttonStyle(.mfSecondary)
            }
            group("From Mference", page.rows.filter(\.isBuiltIn))
            group("Added by you", page.rows.filter { !$0.isBuiltIn })
            if page.rows.isEmpty {
                Text("No skills yet.").font(MFFont.callout).foregroundStyle(MFColor.secondary)
            }
        }
    }

    @ViewBuilder private func group(_ title: String, _ rows: [SkillRow]) -> some View {
        if !rows.isEmpty {
            VStack(alignment: .leading, spacing: MFSpacing.xxs) {
                Text(title)
                    .font(MFFont.caption.weight(.semibold))
                    .foregroundStyle(MFColor.tertiary)
                    .accessibilityAddTraits(.isHeader)
                ForEach(rows) { row in
                    SkillRowView(row: row, isSelected: failure == nil && row.id == shown) {
                        (selected, failure) = (row.id, nil)
                    } onSwitch: { page.setOn($0, for: row.id) }
                }
            }
        }
    }

    private var shown: SkillRow.ID? { Self.shown(selected, in: page.rows) }

    /// The skill on screen stays there when others come or change.
    private func hold() { selected = shown }

    /// The chosen skill, or the first one that waits for the person.
    static func shown(_ selected: SkillRow.ID?, in rows: [SkillRow]) -> SkillRow.ID? {
        rows.first { $0.id == selected }?.id ?? (rows.first { $0.status == .review } ?? rows.first)?.id
    }

    /// The switch beside a skill's instructions. That skill stays on screen:
    /// the next one that waits, with a Turn on of its own, must not take its
    /// place under the pointer.
    static func setOn(_ on: Bool, for id: SkillRow.ID, on page: any SkillsPage, selected: inout SkillRow.ID?) {
        selected = id
        page.setOn(on, for: id)
    }

    // MARK: Detail

    @ViewBuilder private var detail: some View {
        if let failure {
            VStack(alignment: .leading, spacing: MFSpacing.l) {
                Text("“\(failure.folder)” can't be added")
                    .font(MFFont.largeTitle)
                    .foregroundStyle(MFColor.ink)
                    .accessibilityAddTraits(.isHeader)
                SkillPoints(points: failure.reasons, systemImage: "xmark", tint: MFColor.danger)
                HStack(spacing: MFSpacing.compact) {
                    Button("Choose another folder…") { choosesFolder = true }.buttonStyle(MFButtonStyle(.primary, size: .medium))
                    Button("Close") { self.failure = nil }.buttonStyle(MFButtonStyle(.secondary, size: .medium))
                }
            }
        } else if let id = shown, let card = page.card(for: id) {
            SkillCardView(card: card) { Self.setOn($0, for: id, on: page, selected: &selected) } onShowFolder: { page.showFolder(of: id) } onRemove: {
                Task { if await page.remove(id) { selected = nil } }
            }
        } else {
            VStack(alignment: .leading, spacing: MFSpacing.s) {
                Text("A skill is a set of instructions for one kind of task")
                    .font(MFFont.sectionTitle)
                    .foregroundStyle(MFColor.ink)
                Text("Choose a folder with a SKILL.md file, or drop it here. You see what it says and which tools it "
                    + "asks for before you turn it on. It can use only those tools, and your chat's permission still "
                    + "applies.")
                    .font(MFFont.callout)
                    .foregroundStyle(MFColor.secondary)
                    .lineSpacing(MFLineSpacing.normal)
            }
        }
    }
}

/// A list on the left and the chosen item on the right.
struct SkillsSplit<List: View, Detail: View>: View {
    /// The chosen item: another one starts at its top.
    var item: SkillRow.ID?
    @ViewBuilder let list: List
    @ViewBuilder let detail: Detail

    var body: some View {
        GeometryReader { space in
            HStack(spacing: 0) {
                MFScroll { list.padding(MFSpacing.xl) }
                    .frame(width: SkillsLayout.listWidth(in: space.size.width))
                Rectangle().fill(MFColor.hairline).frame(width: MFLayout.hairline)
                MFScroll {
                    detail
                        .frame(maxWidth: SkillsLayout.detailWidth, alignment: .leading)
                        .frame(maxWidth: .infinity, alignment: .leading)
                        .padding(MFSpacing.xl)
                }
                .id(item)
                .background(MFColor.surface)
            }
        }
        .background(MFColor.canvas)
    }
}

enum SkillsLayout {
    /// The board's 424 points, less in a narrow window.
    static func listWidth(in width: CGFloat) -> CGFloat { min(max(width * 0.4, 320), 424) }
    static let detailWidth: CGFloat = 640
    static let iconTile: CGFloat = 34
}

struct SkillRowView: View {
    let row: SkillRow
    let isSelected: Bool
    let onSelect: () -> Void
    let onSwitch: (Bool) -> Void

    var body: some View {
        HStack(spacing: MFSpacing.m) {
            Button(action: onSelect) {
                HStack(spacing: MFSpacing.m) {
                    Image(systemName: row.systemImage)
                        .foregroundStyle(MFColor.accent)
                        .frame(width: SkillsLayout.iconTile, height: SkillsLayout.iconTile)
                        .background(isSelected ? MFColor.surface : MFColor.accentFillFaint,
                                    in: RoundedRectangle(cornerRadius: MFRadius.m))
                        .accessibilityHidden(true)
                    VStack(alignment: .leading, spacing: MFSpacing.xxs) {
                        Text(row.title).font(MFFont.rowTitle).foregroundStyle(MFColor.ink).lineLimit(1)
                        Text(row.detail).font(MFFont.preview).foregroundStyle(MFColor.secondary).lineLimit(2)
                    }
                    Spacer(minLength: 0)
                }
                .contentShape(Rectangle())
            }
            .buttonStyle(.plain)
            .accessibilityAddTraits(isSelected ? .isSelected : [])
            switch row.status {
            case .on, .off:
                Toggle(row.title, isOn: Binding(get: { row.status == .on }, set: { onSwitch($0) }))
                    .toggleStyle(.mf)
                    .labelsHidden()
            case .review: MFChip("Review", tone: .preview)
            case .broken: MFChip("Can't be used")
            }
        }
        .padding(.horizontal, MFSpacing.m)
        .padding(.vertical, MFSpacing.compact)
        .background(isSelected ? MFColor.accentFill : .clear, in: RoundedRectangle(cornerRadius: MFRadius.m))
    }
}

/// Points from the skill's author, or reasons, each with a mark.
struct SkillPoints: View {
    let points: [String]
    let systemImage: String
    let tint: Color

    var body: some View {
        VStack(alignment: .leading, spacing: MFSpacing.snug) {
            ForEach(points, id: \.self) { point in
                HStack(alignment: .firstTextBaseline, spacing: MFSpacing.s) {
                    Image(systemName: systemImage)
                        .font(MFFont.chip)
                        .foregroundStyle(tint)
                        .accessibilityHidden(true)
                    Text(point)
                        .font(MFFont.callout)
                        .foregroundStyle(MFColor.ink)
                        .fixedSize(horizontal: false, vertical: true)
                }
            }
        }
    }
}

struct SkillCardView: View {
    let card: SkillCard
    let onSwitch: (Bool) -> Void
    let onShowFolder: () -> Void
    let onRemove: () -> Void

    var body: some View {
        VStack(alignment: .leading, spacing: MFSpacing.roomy) {
            VStack(alignment: .leading, spacing: MFSpacing.snug) {
                Text(card.title)
                    .font(MFFont.largeTitle)
                    .foregroundStyle(MFColor.ink)
                    .accessibilityAddTraits(.isHeader)
                secondary(card.summary)
            }
            if let notice = card.notice {
                Text(notice)
                    .font(MFFont.callout)
                    .foregroundStyle(MFColor.preview)
                    .fixedSize(horizontal: false, vertical: true)
                    .padding(.horizontal, MFSpacing.comfortable)
                    .padding(.vertical, MFSpacing.compact)
                    .frame(maxWidth: .infinity, alignment: .leading)
                    .background(MFColor.previewFill, in: RoundedRectangle(cornerRadius: MFRadius.m))
            }
            if !card.problems.isEmpty {
                SkillPoints(points: card.problems, systemImage: "xmark", tint: MFColor.danger)
            }
            if !card.does.isEmpty || !card.never.isEmpty {
                HStack(alignment: .top, spacing: MFSpacing.xl) {
                    points(card.isBuiltIn ? "What it does" : "What it says it does", card.does, "checkmark", MFColor.accent)
                    points(card.isBuiltIn ? "What it never does" : "What it says it never does", card.never, "xmark",
                           MFColor.danger)
                }
            }
            if !card.toolNote.isEmpty {
                section("Tools it can use") {
                    if !card.tools.isEmpty {
                        FlowLayout(spacing: MFSpacing.s) {
                            ForEach(card.tools) { tool in
                                MFChip(tool.asks ? tool.title + " · asks first" : tool.title,
                                       tone: tool.asks ? .preview : .neutral)
                            }
                        }
                    }
                    secondary(card.toolNote)
                }
            }
            if !card.instructions.isEmpty {
                section("Instructions") {
                    Text(card.instructions)
                        .font(MFFont.callout)
                        .foregroundStyle(MFColor.secondary)
                        .lineSpacing(MFLineSpacing.normal)
                        .textSelection(.enabled)
                        .fixedSize(horizontal: false, vertical: true)
                        .padding(MFSpacing.comfortable)
                        .frame(maxWidth: .infinity, alignment: .leading)
                        .background(MFColor.canvas, in: RoundedRectangle(cornerRadius: MFRadius.l))
                        .overlay(RoundedRectangle(cornerRadius: MFRadius.l)
                            .strokeBorder(MFColor.hairline, lineWidth: MFLayout.hairline))
                    if !card.files.isEmpty {
                        secondary("It can also read: " + card.files.joined(separator: ", "))
                    }
                }
            }
            HStack(spacing: MFSpacing.compact) {
                if card.isOn {
                    Button("Turn off") { onSwitch(false) }.buttonStyle(MFButtonStyle(.secondary, size: .medium))
                } else if card.problems.isEmpty {
                    Button("Turn on") { onSwitch(true) }.buttonStyle(MFButtonStyle(.primary, size: .medium))
                }
                if !card.isBuiltIn {
                    Button("Show the folder", action: onShowFolder).buttonStyle(MFButtonStyle(.secondary, size: .medium))
                    Button(action: onRemove) { Text("Remove").foregroundStyle(MFColor.danger) }
                        .buttonStyle(MFButtonStyle(.secondary, size: .medium))
                        .help("Moves the skill's folder to the Trash")
                }
            }
        }
    }

    private func secondary(_ text: String) -> some View {
        Text(text)
            .font(MFFont.callout)
            .foregroundStyle(MFColor.secondary)
            .fixedSize(horizontal: false, vertical: true)
    }

    private func section(_ title: String, @ViewBuilder content: () -> some View) -> some View {
        VStack(alignment: .leading, spacing: MFSpacing.s) {
            Text(title)
                .font(MFFont.headline)
                .foregroundStyle(MFColor.ink)
                .accessibilityAddTraits(.isHeader)
            content()
        }
    }

    @ViewBuilder private func points(_ title: String, _ points: [String], _ image: String, _ tint: Color) -> some View {
        if !points.isEmpty {
            section(title) { SkillPoints(points: points, systemImage: image, tint: tint) }
                .frame(maxWidth: .infinity, alignment: .leading)
        }
    }
}
