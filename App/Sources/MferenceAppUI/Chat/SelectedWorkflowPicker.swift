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
}

/// Inserts a starter into the parent's editable question without submitting it.
struct SelectedWorkflowPicker: View {
    @Binding var question: String
    let sources: [SelectedSource]

    var body: some View {
        Menu {
            ForEach(SelectedWorkflow.allCases, id: \.self) { starter in
                let enabled = available(starter)
                Button(starter == .compare && !enabled ? "Compare sources (select at least two)" : starter.title) {
                    choose(starter)
                }
                .disabled(!enabled)
            }
        } label: {
            Label("Question starters", systemImage: "text.badge.plus")
                .font(MFFont.calloutEmphasis)
        }
        .fixedSize()
        .disabled(sources.isEmpty)
        .help(sources.isEmpty ? "Select a source first" : "Add a starter to your question, then edit it before asking.")
    }

    private func available(_ starter: SelectedWorkflow) -> Bool {
        guard let first = sources.first else { return false }
        return starter != .compare || sources.contains { $0.id != first.id }
    }

    func choose(_ starter: SelectedWorkflow) {
        guard available(starter) else { return }
        // Only replace an intact starter paragraph. Preserve any user text verbatim.
        let current = question
        let previous = SelectedWorkflow.allCases.first {
            current == $0.question || current.hasPrefix($0.question + "\n\n")
        }
        if let previous {
            question = starter.question + String(current.dropFirst(previous.question.count))
        } else {
            question = current.isEmpty ? starter.question : starter.question + "\n\n" + current
        }
    }
}
