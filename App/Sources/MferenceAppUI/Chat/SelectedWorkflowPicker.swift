import MferenceAppCore
import MferenceDesign
import SwiftUI

enum SelectedWorkflow: CaseIterable {
    case meetingFollowUp, inbox, project, compare

    var title: String {
        switch self {
        case .meetingFollowUp: "Meeting follow-up"
        case .inbox: "Inbox triage"
        case .project: "Project update"
        case .compare: "Compare sources"
        }
    }

    var question: String {
        let request = switch self {
        case .meetingFollowUp:
            "Draft a short meeting follow-up for review. Include decisions, next steps and any named owners or deadlines."
        case .inbox:
            "Which messages need a reply first and why? List any deadlines and draft a reply to the most urgent message for my review."
        case .project:
            "Draft a project update covering progress, blockers and next steps. Separate confirmed plans from suggestions."
        case .compare:
            "Where do the sources agree or conflict? Show the evidence on each side and flag what remains unresolved."
        }
        return request + " Use only the selected sources. Cite facts by source number, like [1], and flag missing details."
    }

    /// Only a complete, unchanged first line belongs to the picker.
    static func starter(in question: String) -> Self? {
        let firstLine = question.prefix { !$0.isNewline }
        return allCases.first { firstLine == $0.question }
    }
}

/// Inserts a starter into the parent's editable question without submitting it.
struct SelectedWorkflowPicker: View {
    @Binding var question: String
    let sources: [SelectedSource]
    var focusQuestion: () -> Void = {}

    var body: some View {
        let active = SelectedWorkflow.starter(in: question)
        Menu {
            ForEach(SelectedWorkflow.allCases, id: \.self) { starter in
                let enabled = available(starter)
                let title = starter == .compare && !enabled ? "Compare sources (select at least two)" : starter.title
                Button {
                    choose(starter)
                } label: {
                    if starter == active {
                        Label(title, systemImage: "checkmark")
                    } else {
                        Text(title)
                    }
                }
                .disabled(!enabled)
            }
            if active != nil {
                Divider()
                Button("Remove starter", action: removeStarter)
                    .accessibilityHint("Keeps your question and follow-up lines.")
            }
        } label: {
            Label("Question starters", systemImage: "text.badge.plus")
                .font(MFFont.calloutEmphasis)
        }
        .fixedSize()
        .disabled(sources.isEmpty && active == nil)
        .accessibilityValue(active?.title ?? "No starter selected")
        .help(active != nil ? "Change or remove the starter and keep your own lines."
              : sources.isEmpty ? "Select a source first" : "Add an editable starter above your question.")
    }

    private func available(_ starter: SelectedWorkflow) -> Bool {
        guard let first = sources.first else { return false }
        return starter != .compare || sources.contains { $0.id != first.id }
    }

    func choose(_ starter: SelectedWorkflow) {
        guard available(starter) else { return }
        let current = question
        if let previous = SelectedWorkflow.starter(in: current) {
            question = starter.question + String(current.dropFirst(previous.question.count))
        } else {
            question = current.isEmpty ? starter.question : starter.question + "\n\n" + current
        }
        focusQuestion()
    }

    func removeStarter() {
        let current = question
        guard let starter = SelectedWorkflow.starter(in: current) else { return }
        let rest = current.dropFirst(starter.question.count)
        // Remove at most the two line breaks inserted above an existing question.
        let separator = rest.prefix(2).prefix(while: \.isNewline)
        question = String(rest.dropFirst(separator.count))
        focusQuestion()
    }
}
