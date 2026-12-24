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

    @Test func arrowKeysMoveALongApprovalWithinItsText() {
        #expect(!ApprovalTextScroll(offset: 0, room: 0.5).isLong)
        let start = ApprovalTextScroll(offset: 0, room: 50)
        #expect(start.isLong)
        #expect(start.offset(after: -1) == 0)
        #expect(start.offset(after: 1) == HarnessMetrics.approvalTextStep)
        #expect(ApprovalTextScroll(offset: 40, room: 50).offset(after: 1) == 50)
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
