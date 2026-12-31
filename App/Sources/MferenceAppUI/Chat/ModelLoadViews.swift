import MferenceAppCore
import MferenceDesign
import SwiftUI

/// "Loading Qwen 4 · 15 GB · about 30 s left", a bar, and "Use Mezzo
/// instead" (board 7, issue #9). Shown above the composer while this chat's
/// model loads; a message sent meanwhile waits for it.
struct ModelLoadCard: View {
    @Bindable var model: ChatViewModel
    let load: ModelLoadProgress
    @Environment(\.mfRendersStatically) private var rendersStatically

    var body: some View {
        TimelineView(.periodic(from: load.startedAt, by: 1)) { context in
            let now = rendersStatically ? load.startedAt.addingTimeInterval(load.expectedSeconds * 0.35) : context.date
            VStack(alignment: .leading, spacing: MFSpacing.s) {
                HStack(alignment: .firstTextBaseline, spacing: MFSpacing.s) {
                    Text(Self.title(load))
                        .font(MFFont.calloutSemibold)
                        .foregroundStyle(MFColor.ink)
                    Text("· \(load.timeLeft(at: now))")
                        .font(MFFont.caption)
                        .foregroundStyle(MFColor.tertiary)
                    Spacer(minLength: MFSpacing.s)
                    if model.canUseGemmaInstead {
                        Button("Use \(AppModel.gemma4_12b.name) instead") { model.useGemmaInstead() }
                            .buttonStyle(MFButtonStyle(.secondary))
                            .help("\(AppModel.gemma4_12b.name) answers once the current model finishes loading.")
                    }
                }
                MFProgressBar(load.fraction(at: now), label: Self.title(load))
                Text(Self.detail(waiting: model.isWaitingForLoad, behind: model.modelWaitingBehindLoad))
                    .font(MFFont.caption)
                    .foregroundStyle(MFColor.secondary)
                    .fixedSize(horizontal: false, vertical: true)
            }
        }
        .padding(MFSpacing.comfortable)
        .background(MFColor.surface, in: RoundedRectangle(cornerRadius: MFRadius.l))
        .overlay(RoundedRectangle(cornerRadius: MFRadius.l).strokeBorder(MFColor.hairline))
        .accessibilityElement(children: .contain)
    }

    /// "Loading Qwen 4 · 15 GB".
    static func title(_ load: ModelLoadProgress) -> String {
        let size = load.sizeBytes > 0 ? " · \(ModelFormat.bytes(Int64(clamping: load.sizeBytes)))" : ""
        return "Loading \(load.model.shortName)\(size)"
    }

    /// `behind`: this chat's answer is on another model, waiting for this
    /// load to end (a load that started can't be stopped).
    static func detail(waiting: Bool, behind: AppModel? = nil) -> String {
        if let behind { return "A load that started can’t be stopped. \(behind.shortName) answers once this load ends." }
        return waiting ? "Reading the model from disk. Your message sends as soon as it is ready."
                       : "Reading the model from disk. You can write now; it sends once the model is ready."
    }
}

/// Why this new chat is not on the model picked last (it is gone).
struct ModelNoteNotice: View {
    let note: String
    let openModelLibrary: () -> Void

    var body: some View {
        HStack(spacing: MFSpacing.compact) {
            Text(note)
                .font(MFFont.preview)
                .foregroundStyle(MFColor.secondary)
                .fixedSize(horizontal: false, vertical: true)
            Spacer(minLength: MFSpacing.s)
            Button("Manage models", action: openModelLibrary)
                .buttonStyle(.plain)
                .font(MFFont.preview.weight(.medium))
                .foregroundStyle(MFColor.accent)
        }
        .padding(.horizontal, MFSpacing.comfortable)
        .padding(.vertical, MFSpacing.compact)
        .background(MFColor.approvalFill, in: RoundedRectangle(cornerRadius: MFRadius.m))
        .overlay(RoundedRectangle(cornerRadius: MFRadius.m).strokeBorder(MFColor.approvalBorder))
        .accessibilityElement(children: .contain)
    }
}
