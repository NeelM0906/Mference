import AppKit
import MferenceAppCore
import MferenceDesign
import SwiftUI
import UniformTypeIdentifiers

/// The message box: composer v2 (`HarnessComposer`) over the chat model,
/// with today's attachments (+ menu, drop, ⌘V), Web and Files chips and the
/// web and image-understanding questions. The model seat replaces the
/// picker; the permission seat and approvals wait for the tool pipeline.
struct Composer: View {
    @Bindable var model: ChatViewModel
    let harness: LiveChatHarness
    @Binding var menu: ComposerMenu?
    let actions: ChatActions
    /// The open panel being shown: files or images.
    @State private var importing: ChatAttachment.Kind?
    @State private var dropTargeted = false

    var body: some View {
        HarnessComposer(draft: $model.draft, models: HarnessComposerModels(harness),
                        web: webChip, files: model.offersFiles ? filesChip : nil,
                        canSend: model.canSend, onSend: model.send,
                        placeholder: model.webEnabled && model.webBlockedReason == nil
                            ? "Ask anything. Web searches go out through SearXNG."
                            : "Ask anything. It stays on this Mac.",
                        attachments: model.pendingAttachments.isEmpty ? nil : AnyView(attachmentRow),
                        attachControl: AnyView(moreMenu),
                        pasteAttachment: {
                            guard let content = ChatPasteContent.read(.general) else { return false }
                            model.paste(content)
                            return true
                        },
                        onManageModels: actions.openModelLibrary,
                        onToolSettings: actions.openToolSettings,
                        menu: $menu)
            .overlay {
                if dropTargeted {
                    RoundedRectangle(cornerRadius: MFRadius.xl)
                        .strokeBorder(MFColor.accent)
                        .allowsHitTesting(false)
                }
            }
            .dropDestination(for: URL.self) { urls, _ in
                let files = urls.filter(\.isFileURL)
                guard !files.isEmpty else { return false }
                model.attach(files)
                return true
            } isTargeted: { dropTargeted = $0 }
            .fileImporter(isPresented: Binding(get: { importing != nil }, set: { if !$0 { importing = nil } }),
                          allowedContentTypes: Self.contentTypes(for: importing ?? .document),
                          allowsMultipleSelection: true) { result in
                if case .success(let urls) = result { model.attach(urls) }
            }
            .onChange(of: menu) { _, open in
                // The seat's list re-reads the models as it opens: Apple
                // Intelligence may have been turned on since.
                if case .model = open { model.refreshModels() }
            }
            .confirmationDialog("Turn on web search?", isPresented: Binding(
                get: { model.webConsentRequested },
                set: { if !$0 { model.declineWebConsent() } })) {
                Button("Turn on web search") { model.confirmWebConsent() }
                Button("Not now", role: .cancel) { model.declineWebConsent() }
            } message: {
                Text("The model still runs on this Mac. When it searches, its queries, which can include words from your chat, go to search engines through SearXNG on this Mac, and the pages it reads are fetched from this Mac. You can turn this off in Settings > Privacy.")
            }
            .confirmationDialog(model.imageUnderstandingOffer?.title ?? "", isPresented: Binding(
                get: { model.imageUnderstandingOffer != nil },
                set: { if !$0 { model.declineImageUnderstandingOffer() } }),
                presenting: model.imageUnderstandingOffer) { _ in
                Button("Download") { model.acceptImageUnderstandingOffer() }
                Button("Not now", role: .cancel) { model.declineImageUnderstandingOffer() }
            } message: { offer in
                Text(offer.message)
            }
    }

    /// "+": attach files or images to the next message.
    private var moreMenu: some View {
        Menu {
            Button {
                importing = .document
            } label: {
                Label("Add files…", systemImage: "doc")
            }
            Button {
                importing = .image
            } label: {
                Label("Add images…", systemImage: "photo")
            }
            Section {
                Text("PDFs, documents and text are read on this Mac. \(model.imageCaption).")
            }
        } label: {
            Image(systemName: "plus")
                .font(MFFont.calloutEmphasis)
                .foregroundStyle(MFColor.secondary)
                .frame(width: ChatMetrics.controlHeight, height: ChatMetrics.controlHeight)
                .overlay(Circle().strokeBorder(MFColor.hairline))
                .contentShape(Circle())
        }
        .menuStyle(.button)
        .buttonStyle(.plain)
        .menuIndicator(.hidden)
        .fixedSize()
        .disabled(!model.canAttach)
        .help("Attach files or images")
        .accessibilityLabel("Attach files")
    }

    /// The files waiting to be sent, one chip each.
    private var attachmentRow: some View {
        ScrollView(.horizontal) {
            HStack(spacing: MFSpacing.xs + MFSpacing.xxs) {
                ForEach(model.pendingAttachments) { pending in
                    AttachmentChip(pending: pending) { model.removeAttachment(pending.id) }
                }
            }
        }
        .scrollIndicators(.never)
        .accessibilityElement(children: .contain)
        .accessibilityLabel("Attached files")
    }

    /// The open panel's file types for files or images.
    static func contentTypes(for kind: ChatAttachment.Kind) -> [UTType] {
        let extensions = kind == .image ? ChatAttachmentReader.imageExtensions
                                        : ChatAttachmentReader.documentExtensions
        var seen = Set<UTType>()
        return extensions.compactMap { UTType(filenameExtension: $0) }.filter { seen.insert($0).inserted }
    }

    private var webChip: ComposerChipState {
        let blocked = model.webBlockedReason
        return ComposerChipState(
            title: "Web",
            systemImage: blocked == nil || model.webBlockedByModel ? "globe" : "wifi.slash",
            isOn: model.webEnabled, blockedReason: blocked, accessibilityLabel: "Web search",
            accessibilityHint: blocked == nil ? "Searches go through SearXNG on this Mac; pages are fetched from this Mac"
                : model.webBlockedByModel ? "Apple’s model answers without the web. Choose Quick or Deep to search"
                : "Turn off offline mode in Settings to search the web",
            toggle: { model.setWebEnabled(!model.webEnabled) })
    }

    /// Files: answer from this Mac's files with Find (per chat, like Web).
    private var filesChip: ComposerChipState {
        let blocked = model.filesBlockedReason
        return ComposerChipState(
            title: "Files", systemImage: "folder", isOn: model.filesEnabled, blockedReason: blocked,
            accessibilityLabel: "Answer from your files",
            accessibilityHint: blocked == nil ? "Searches the files on this Mac with Find; nothing leaves this Mac"
                : "Turn on Find to answer from your files",
            toggle: { model.setFilesEnabled(!model.filesEnabled) })
    }
}

/// Starters under the composer (mockup 02), in a chat with no messages yet:
/// from the first send on, the space goes back to the conversation (owner
/// decision).
struct SuggestionChips: View {
    @Bindable var model: ChatViewModel
    let actions: ChatActions

    static func isShown(in model: ChatViewModel) -> Bool {
        model.messages.isEmpty && model.visibleStreaming == nil
    }

    var body: some View {
        HStack(spacing: MFSpacing.xs + MFSpacing.xxs) {
            chip("Answer from the web") {
                model.setWebEnabled(true)
            }
            chip("Draft a reply") {
                model.draft = "Draft a reply to this message:\n"
            }
            chip("Plan my week") {
                model.draft = "Help me plan my week. Here is what I have on: "
            }
            chip("Scan a document") {
                actions.openSection(.scan)
            }
        }
    }

    private func chip(_ title: String, action: @escaping () -> Void) -> some View {
        Button(action: action) {
            Text(title)
                .font(MFFont.chip)
                .foregroundStyle(MFColor.secondary)
                .padding(.horizontal, MFSpacing.s + MFSpacing.xxs)
                .frame(height: ChatMetrics.controlHeight)
                .background(MFColor.surface.opacity(0.7), in: Capsule())
                .overlay(Capsule().strokeBorder(MFColor.hairline))
                .contentShape(Capsule())
        }
        .buttonStyle(.plain)
    }
}
