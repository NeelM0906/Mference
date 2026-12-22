import MferenceDesign
import SwiftUI

/// The caller owns the draft. The editor treats citations, links and markup as plain text.
struct SelectedWorkflowDraft: View {
    @Binding var text: String

    var body: some View {
        VStack(alignment: .leading, spacing: MFSpacing.s) {
            Text("Unsent draft")
                .font(MFFont.headline)
                .foregroundStyle(MFColor.ink)
                .accessibilityAddTraits(.isHeader)
            TextEditor(text: $text)
                .font(MFFont.body)
                .foregroundStyle(MFColor.ink)
                .scrollContentBackground(.hidden)
                .frame(height: ChatMetrics.controlHeight * 5)
                .padding(MFSpacing.s)
                .background(MFColor.canvas, in: RoundedRectangle(cornerRadius: MFRadius.s))
                .overlay(RoundedRectangle(cornerRadius: MFRadius.s).strokeBorder(MFColor.hairline))
                .accessibilityLabel("Edit unsent draft")
            Text("Check names, dates and commitments against the selected sources before sharing.")
                .font(MFFont.caption)
                .foregroundStyle(MFColor.secondary)
                .fixedSize(horizontal: false, vertical: true)
        }
    }
}
