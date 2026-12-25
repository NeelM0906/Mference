import AppKit
import MferenceAppCore
@testable import MferenceAppUI
import MferenceDesign
import SwiftUI
import Testing

/// Composer v2 and the long-chat rows on preview data (harness adoption
/// boards 1-7). Rendered in a window, as the chat snapshots are, so text
/// fields and scroll views draw; set `MFERENCE_SNAPSHOT_DIR` to keep the
/// PNGs (2x) for design sign-off.
@MainActor
@Suite(.serialized) struct HarnessSnapshotTests {
    private static let wide = CGSize(width: 1280, height: 820)

    @Test(arguments: HarnessChatShowcase.Scene.allCases)
    func chatScenes(_ scene: HarnessChatShowcase.Scene) throws {
        try Self.render(HarnessChatShowcase(scene: scene), name: "harness-\(scene.rawValue)")
    }

    @Test func chatInDarkMode() throws {
        _ = try Self.render(HarnessChatShowcase(scene: .longChat), name: "harness-longChat-dark", colorScheme: .dark)
        _ = try Self.render(HarnessPartsBoard(board: .seats), name: "harness-seats-dark",
                            size: CGSize(width: 1400, height: 820), colorScheme: .dark)
    }

    @Test func seatMenusOpenOverTheMessages() throws {
        _ = try Self.render(HarnessChatShowcase(scene: .chat, menu: .model(.models)), name: "harness-chat-model-seat")
        _ = try Self.render(HarnessChatShowcase(scene: .chat, menu: .permission(confirming: false)),
                            name: "harness-chat-permission-seat")
    }

    @Test func theSlashMenuAndTheSkillChipDraw() throws {
        func chat(_ name: String, draft: String = "", skills: [SkillChoice] = HarnessPreview.skills,
                  skill: SkillChoice.ID? = nil, scheme: ColorScheme = .light) throws -> Data {
            try Data(contentsOf: Self.render(HarnessChatShowcase(scene: .chat, draft: draft, skills: skills, skill: skill),
                                             name: name, colorScheme: scheme))
        }
        #expect(try chat("harness-slash", draft: "/un") != chat("harness-slash-none", draft: "/un", skills: []))
        #expect(try chat("harness-skill-chip", skill: "weekly-review") != chat("harness-skill-none"))
        _ = try chat("harness-slash-dark", draft: "/un", scheme: .dark)
        _ = try Self.render(SkillInUseChip(skill: SkillInUse(title: "Home repairs", needsReview: true)) {},
                            name: "harness-skill-chip-changed", size: CGSize(width: 360, height: 60))
        // The menu is as tall as its rows, not as tall as it may be.
        func height(_ count: Int) -> CGFloat {
            NSHostingView(rootView: SlashMenuView(rows: Array(HarnessPreview.skills.prefix(count)), highlight: 0,
                                                  onPoint: { _ in }, onPick: { _ in })
                .fixedSize(horizontal: false, vertical: true)).fittingSize.height
        }
        #expect(height(1) < height(3))
        #expect(height(3) < HarnessMetrics.seatMenuMaxHeight)
    }

    @Test func partsBoards() throws {
        _ = try Self.render(HarnessPartsBoard(board: .seats), name: "harness-seats", size: CGSize(width: 1400, height: 820))
        _ = try Self.render(HarnessPartsBoard(board: .metrics), name: "harness-metrics")
    }

    /// A mail draft can be any length. Its card once grew with it, past the
    /// window, while Return still approved it.
    @Test func aLongApprovalScrollsInsideItsCard() throws {
        func height(lines: Int) -> CGFloat {
            NSHostingView(rootView: Self.approval(lines: lines).frame(width: 640)).fittingSize.height
        }
        #expect(height(lines: 1) < height(lines: 4), "a short text takes the height it needs")
        #expect(height(lines: 400) == height(lines: 40), "a long one does not make the card taller")
        // The smallest window also shows the toolbar, the metrics row and
        // the longest note under the buttons.
        #expect(height(lines: 400) < MFLayout.minimumWindow.height * 0.6)
        for lines in [1, 4, 40] {
            _ = try Self.render(Self.approval(lines: lines).frame(width: 640), name: "harness-approval-\(lines)-lines",
                                size: CGSize(width: 720, height: 420))
        }
    }

    private static func approval(lines: Int) -> some View {
        ComposerApprovalCard(request: ApprovalCardRequest(
            question: "Write this draft in Mail?", systemImage: "envelope",
            previewTitle: "Casa do Patio: our stay in March",
            previewDetail: (1...lines).map { "Line \($0) of the draft, as the person reads it." }.joined(separator: "\n"))) { _ in }
    }

    /// Boxes to tick, in the chat and 300 points wide in the browser window.
    @Test func approvalsWithBoxesAndNarrowOnesDraw() throws {
        func card(_ count: Int) -> some View {
            ComposerApprovalCard(request: ApprovalCardRequest(
                question: "Unsubscribe from these?", systemImage: "envelope",
                previewDetail: "Each gets one web request that says you want to leave.",
                choices: (0..<count).map {
                    ToolChoice(id: "\($0)", title: "deals\($0)@skyline.example (Skyline Deals)",
                               detail: "https://skyline.example/leave?list=weekly&id=8f3c1b7a\($0)", isOn: $0 != 1)
                })) { _ in }
        }
        let long = NSHostingView(rootView: card(20).frame(width: 640)).fittingSize.height
        #expect(long < MFLayout.minimumWindow.height * 0.6, "20 senders stay inside the window")
        _ = try Self.render(card(3).frame(width: 640), name: "harness-approval-boxes", size: CGSize(width: 720, height: 420))
        _ = try Self.render(card(20).frame(width: 640), name: "harness-approval-boxes-long",
                            size: CGSize(width: 720, height: 460), colorScheme: .dark)
        _ = try Self.render(ComposerApprovalCard(request: HarnessPreview.eventApproval) { _ in }.frame(width: 300),
                            name: "harness-approval-narrow", size: CGSize(width: 360, height: 420))
    }

    /// Mail in a chat: the first look, a search that holds something from a
    /// mail, and the step that needs Mference opened again.
    @Test(arguments: [ColorScheme.light, .dark]) func mailInAChatDraws(scheme: ColorScheme) throws {
        func card(_ tool: String, _ plugin: String, _ shown: ToolPresentation, grant: ToolGrant? = nil) -> some View {
            ComposerApprovalCard(request: LiveChatMapping.card(ToolApprovalRequest(
                conversation: UUID(), toolName: tool, pluginID: plugin, effect: .reads, presentation: shown,
                mayAllowForChat: grant != nil, grant: grant), position: 1, total: 1)) { _ in }.frame(width: 640)
        }
        let suffix = scheme == .dark ? "-dark" : ""
        _ = try Self.render(card("find_mail", "mail-tools", ToolPresentation(title: "Search your mail", summary: "Priya invoice"),
                                 grant: .scope(plugin: "mail-tools", "your mail")),
                            name: "mail-first-look" + suffix, size: CGSize(width: 720, height: 260), colorScheme: scheme)
        _ = try Self.render(card("web_search", "web", ToolPresentation(
            title: "Search the web",
            summary: "This would send “KX42-77319”, from your files, notes or messages, in a web search. "
                + "A yes counts for the same details there until this answer is done.",
            kind: .web, preview: "Search: KX42-77319")),
            name: "mail-code-leaves" + suffix, size: CGSize(width: 720, height: 280), colorScheme: scheme)
        let group = ToolStepGroup(rows: [
            ToolStepRow(kind: .findTools, subject: "mail", outcome: .done(nil)),
            ToolStepRow(kind: .searchMail, subject: "Priya", outcome: .failed("Did not work"), open: .reopenMference)],
            duration: 3)
        _ = try Self.render(ToolStepGroupView(group: group).environment(\.openToolTarget, OpenToolTargetAction { _ in })
            .padding(MFSpacing.xl).frame(width: 640), name: "mail-reopen" + suffix,
                            size: CGSize(width: 720, height: 160), colorScheme: scheme)
    }

    @Test func arrowKeysMoveALongApprovalWithinItsText() {
        #expect(!ApprovalTextScroll(offset: 0, room: 0.5).isLong)
        let start = ApprovalTextScroll(offset: 0, room: 50)
        #expect(start.isLong)
        #expect(start.offset(after: -1) == 0)
        #expect(start.offset(after: 1) == HarnessMetrics.approvalTextStep)
        #expect(ApprovalTextScroll(offset: 40, room: 50).offset(after: 1) == 50)
        let middle = ApprovalTextScroll(offset: 300, room: 900)
        #expect(middle.offset(after: ApprovalTextScroll.steps(for: .end) ?? 0) == 900)
        #expect(middle.offset(after: ApprovalTextScroll.steps(for: .home) ?? 0) == 0)
        #expect(ApprovalTextScroll.steps(for: .pageDown) == 5)
        #expect(ApprovalTextScroll.steps(for: .return) == nil && ApprovalTextScroll.steps(for: "s") == nil)
    }

    @Test func settingsChatAndTools() throws {
        _ = try Self.render(SettingsView(tools: HarnessPreviewTools(), pane: .chat), name: "harness-settings-tools",
                            size: CGSize(width: 1280, height: 1100))
    }

    /// Renders `view` in a borderless window at `size` and writes a 2x PNG.
    @discardableResult
    static func render(_ view: some View, name: String, size: CGSize = wide,
                       colorScheme: ColorScheme = .light) throws -> URL {
        MFFontRegistry.registerBundledFonts()
        let hosting = NSHostingView(rootView: view.frame(width: size.width, height: size.height)
            .background(MFColor.canvas)
            .environment(\.colorScheme, colorScheme))
        hosting.frame = CGRect(origin: .zero, size: size)
        let window = NSWindow(contentRect: hosting.frame, styleMask: [.borderless], backing: .buffered, defer: false)
        window.contentView = hosting
        window.appearance = NSAppearance(named: colorScheme == .dark ? .darkAqua : .aqua)
        hosting.layoutSubtreeIfNeeded()
        let rep = try #require(NSBitmapImageRep(bitmapDataPlanes: nil, pixelsWide: Int(size.width * 2),
                                                pixelsHigh: Int(size.height * 2), bitsPerSample: 8,
                                                samplesPerPixel: 4, hasAlpha: true, isPlanar: false,
                                                colorSpaceName: .deviceRGB, bytesPerRow: 0, bitsPerPixel: 0))
        rep.size = size
        hosting.cacheDisplay(in: hosting.bounds, to: rep)
        // A blank or failed render is one flat color.
        #expect(distinctColors(in: rep) > 3, "\(name) rendered blank")
        let png = try #require(rep.representation(using: .png, properties: [:]))
        try FileManager.default.createDirectory(at: Snapshot.outputDirectory, withIntermediateDirectories: true)
        let url = Snapshot.outputDirectory.appendingPathComponent(name + ".png")
        try png.write(to: url)
        return url
    }

    /// Distinct colors on a coarse grid: a blank render has one or two.
    private static func distinctColors(in rep: NSBitmapImageRep) -> Int {
        var seen = Set<String>()
        for y in stride(from: 0, to: rep.pixelsHigh, by: max(1, rep.pixelsHigh / 40)) {
            for x in stride(from: 0, to: rep.pixelsWide, by: max(1, rep.pixelsWide / 40)) {
                if let color = rep.colorAt(x: x, y: y) {
                    seen.insert(String(format: "%.2f %.2f %.2f", color.redComponent, color.greenComponent, color.blueComponent))
                }
            }
        }
        return seen.count
    }
}
