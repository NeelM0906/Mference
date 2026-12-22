import MferenceAppCore
import MferenceDesign
import SwiftUI

struct RememberMessageButton: View {
    let chat: ChatViewModel
    let chatID: UUID
    let message: ChatMessageItem
    @State private var presented = false

    static func canOffer(_ message: ChatMessageItem, isPrivate: Bool) -> Bool {
        !isPrivate && MemoryStore.isUserText(message)
    }

    var body: some View {
        AnswerActionButton(title: "Remember from my message…", systemImage: "bookmark") {
            presented = true
        }
        .disabled(chat.isGenerating || chat.isSummarizing)
        .sheet(isPresented: $presented) {
            RememberMessageSheet(chat: chat, chatID: chatID, message: message)
        }
        .onChange(of: chat.reviewSession) { presented = false }
    }
}

private struct RememberMessageSheet: View {
    let chat: ChatViewModel
    let chatID: UUID
    let message: ChatMessageItem
    @State private var text: String
    @State private var notice: String?
    @State private var saved = false
    @Environment(\.dismiss) private var dismiss

    init(chat: ChatViewModel, chatID: UUID, message: ChatMessageItem) {
        self.chat = chat
        self.chatID = chatID
        self.message = message
        _text = State(initialValue: message.content)
    }

    var body: some View {
        VStack(alignment: .leading, spacing: MFSpacing.m) {
            Text(saved ? "Memory saved on this Mac" : "What should I remember?")
                .font(MFFont.sectionTitle)
            Text("From chat “\(chat.title)”. This memory can inform future replies, including in private chats.")
                .font(MFFont.callout).foregroundStyle(MFColor.secondary)
            if saved {
                Text("You can correct, pause or forget it in Settings › Memory.")
            } else {
                TextEditor(text: $text)
                    .font(MFFont.body)
                    .frame(height: SettingsMetrics.editorSize.height)
                    .accessibilityLabel("Memory text")
                Text("Saves your text and the chat title. Attachments stay out. Deleting this chat or making it private removes the memory.")
                    .font(MFFont.caption).foregroundStyle(MFColor.secondary)
                if let notice {
                    Text(notice).font(MFFont.callout).foregroundStyle(MFColor.preview)
                }
            }
            HStack {
                Spacer()
                if saved {
                    Button("Done") { dismiss() }.buttonStyle(.mfPrimary).keyboardShortcut(.defaultAction)
                } else {
                    Button("Cancel") { dismiss() }.buttonStyle(.mfSecondary).keyboardShortcut(.cancelAction)
                    Button("Remember", action: remember).buttonStyle(.mfPrimary).keyboardShortcut(.defaultAction)
                        .disabled(text.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty)
                }
            }
        }
        .frame(width: SettingsMetrics.editorSize.width)
        .padding(MFSpacing.xl)
    }

    private func remember() {
        guard chat.selectedID == chatID, !chat.isPrivate, !chat.isGenerating,
              !chat.isSummarizing, chat.messages.contains(message) else {
            notice = "The chat changed. Close this preview and check your message."
            return
        }
        do {
            let memory = MemoryStore(context: chat.store.context)
            switch try memory.remember(message, in: chatID, text: text) {
            case .saved: saved = true
            case .duplicate: notice = "Already remembered. Its original source is unchanged."
            case .paused: notice = "This memory is paused. Turn it back on in Settings › Memory."
            case .invalid: notice = "Shorten this to a single fact for future chats."
            case .unavailable: notice = "Only your own text in an available, nonprivate chat can be saved."
            }
        } catch {
            notice = "Couldn’t save this memory. Your edit is still here. Try again."
        }
    }
}
