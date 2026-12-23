import MferenceDesign
import SwiftUI

/// The caller owns the draft. The editor treats citations, links and markup as plain text.
struct SelectedWorkflowDraft: View {
    @Binding var text: String
    @FocusState private var editing: Bool
    @State private var expanded = false

    var isBlank: Bool { text.allSatisfy(\.isWhitespace) }

    var body: some View {
        let blank = isBlank
        VStack(alignment: .leading, spacing: MFSpacing.s) {
            HStack {
                Text("Unsent draft")
                    .font(MFFont.headline)
                    .foregroundStyle(MFColor.ink)
                    .accessibilityAddTraits(.isHeader)
                Spacer()
                Button(expanded ? "Shrink editor" : "Expand editor") {
                    expanded.toggle()
                    editing = true
                }
                .buttonStyle(.mfQuiet)
                .accessibilityLabel(expanded ? "Shrink draft editor" : "Expand draft editor")
            }
            TextEditor(text: $text)
                .focused($editing)
                .font(MFFont.body)
                .foregroundStyle(MFColor.ink)
                .scrollContentBackground(.hidden)
                .frame(height: ChatMetrics.controlHeight * (expanded ? 10 : 5))
                .padding(MFSpacing.s)
                .background(MFColor.canvas, in: RoundedRectangle(cornerRadius: MFRadius.s))
                .overlay(RoundedRectangle(cornerRadius: MFRadius.s)
                    .strokeBorder(editing ? MFColor.accent : MFColor.hairline))
                .accessibilityLabel("Edit unsent draft")
                .accessibilityHint("Plain text. Editing here never sends a message.")
                .onAppear { editing = true }
            Text(blank ? "The draft is empty. Type or paste text to review."
                 : "Check names, dates and commitments against the selected sources before sharing.")
                .font(MFFont.caption)
                .foregroundStyle(blank ? MFColor.preview : MFColor.secondary)
                .fixedSize(horizontal: false, vertical: true)
        }
    }
}
