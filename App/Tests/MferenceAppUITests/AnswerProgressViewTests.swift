import AppKit
import Foundation
import MferenceAppCore
@testable import MferenceAppUI
import MferenceDesign
import SwiftData
import SwiftUI
import Testing

/// Boards 2 and 3 (review #7, #3): the step card while tools run, the
/// stopped-before-answering card, and the "Read N pages" sources strip.
@MainActor
@Suite struct AnswerProgressViewTests {
    static let pages = [
        ChatCitation(number: 1, url: URL(string: "https://digital-strategy.ec.europa.eu/timeline")!,
                     title: "AI Act: application timeline", isRead: true),
        ChatCitation(number: 2, url: URL(string: "https://www.reuters.com/eu-ai-rules")!,
                     title: "EU weighs delay to AI rules", isRead: true),
        ChatCitation(number: 4, url: URL(string: "https://blog.example/ai-act")!, title: "A blog post"),
    ]
    static let steps: [ChatStep] = [
        .search("EU AI Act rules 2026", results: 7),
        .readPage(pages[0].url, title: pages[0].title),
        .readPage(pages[1].url, title: pages[1].title),
        .elapsed(seconds: 38),
    ]

    static func render(_ view: some View, width: CGFloat = 760, name: String? = nil,
                       scheme: ColorScheme = .light) -> NSImage? {
        let content = view.frame(width: width).padding(MFSpacing.xl).background(MFColor.canvas)
            .environment(\.colorScheme, scheme)
        let renderer = ImageRenderer(content: content)
        renderer.scale = 2
        if let name, let dir = ProcessInfo.processInfo.environment["MFERENCE_APP_VISUAL_DIR"],
           let image = renderer.nsImage, let tiff = image.tiffRepresentation,
           let png = NSBitmapImageRep(data: tiff)?.representation(using: .png, properties: [:]) {
            try? FileManager.default.createDirectory(atPath: dir, withIntermediateDirectories: true)
            try? png.write(to: URL(fileURLWithPath: dir).appending(path: "\(name).png"))
        }
        return renderer.nsImage
    }

    @Test func progressCardRenders() {
        let progress = AnswerProgress(startedAt: .now.addingTimeInterval(-41),
                                      activity: .reading([URL(string: "https://tap.example/bags")!]),
                                      canAnswerNow: true)
        let card = AnswerProgressCard(progress: progress, steps: Array(Self.steps.prefix(3)), onAnswerNow: {},
                                      onStop: {})
        #expect(Self.render(card, name: "web-depth-progress-light") != nil)
        #expect(Self.render(card, name: "web-depth-progress-dark", scheme: .dark) != nil)
        #expect(AnswerProgressCard.clock(41) == "0:41")
        #expect(AnswerProgressCard.clock(72) == "1:12")
        #expect(AnswerProgressCard.clock(-3) == "0:00")
    }

    @Test func stoppedCardAndSourcesRender() {
        #expect(Self.render(StoppedBeforeAnsweringCard(steps: Self.steps, onAnswer: {}, onRetry: {}),
                            name: "web-depth-stopped-dark", scheme: .dark) != nil)
        #expect(Self.render(SourcesSection(citations: Self.pages, steps: Self.steps)) != nil)
        #expect(ChatStepsSummary.skimmedNote(steps: Self.steps) == "5 more results were skimmed from their snippets only")
    }

    /// The chat screen with a web answer read from pages, then one stopped
    /// before any text (PNGs with `MFERENCE_APP_VISUAL_DIR`).
    @Test func chatShowsReadPagesAndAStoppedAnswer() async throws {
        let container = try AppModelContainer.inMemory()
        let store = ConversationStore(container: container)
        let conversation = try store.createConversation(model: .quick, webEnabled: true)
        try store.append(to: conversation, role: .user, content: "What changed in the EU AI Act rules this year?")
        try store.append(to: conversation, role: .assistant, content: """
            **Short answer:** from 2 August 2026 most of the Act applies [1].

            - High-risk systems need risk management and logging [1].
            - A delay to part of it is being discussed [2].
            """, model: .quick) {
            $0.steps = Self.steps
            $0.citations = Self.pages
            $0.finishRawValue = ChatFinish.stop.rawValue
        }
        try store.append(to: conversation, role: .user, content: "And the fines?")
        try store.append(to: conversation, role: .assistant, content: "", model: .quick) {
            $0.steps = [.search("EU AI Act fines 2026", results: 6), .readPage(Self.pages[0].url, title: nil),
                        .elapsed(seconds: 12)]
            $0.finishRawValue = ChatFinish.cancelled.rawValue
        }
        let model = ChatViewModel(service: ScriptedEngineService(), store: store)
        model.select(conversation.id)
        #expect(model.messages.count == 4)
        #expect(model.messages[1].stepsTitle == "1 search · read 2 pages · 38 s")
        #expect(model.messages[3].isStoppedBeforeAnswering)
        #expect(model.canAnswerFromGathered)
        let image = try ChatSnapshotTests.render(ChatView(model: model), name: "web-depth-read-pages-and-stopped")
        #expect(image.size == MFLayout.mockupWindow)
    }
}
