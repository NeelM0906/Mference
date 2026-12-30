import AppKit
import Foundation
import MferenceAppCore
import Observation

/// The Skills screen over the app's `SkillLibrary`.
@Observable
public final class LiveSkillsPage: SkillsPage {
    @ObservationIgnored let library: SkillLibrary

    public init(library: SkillLibrary) { self.library = library }

    public var rows: [SkillRow] { library.skills.map(Self.row) }

    public func card(for id: SkillRow.ID) -> SkillCard? {
        skill(id).map { Self.card($0, tools: library.knownTools(), staysOff: library.reasonItStaysOff($0)) }
    }

    public func refresh() async { await library.reload() }

    public func add(_ folder: URL) async -> Result<SkillRow.ID, SkillAddError> {
        do {
            return .success(Self.id(try await library.add(folder)))
        } catch {
            switch error {
            case .problems(let problems): return .failure(SkillAddError(problems.map(\.message)))
            case .failed(let reason): return .failure(SkillAddError([reason]))
            }
        }
    }

    public func setOn(_ on: Bool, for id: SkillRow.ID) {
        guard let skill = skill(id) else { return }
        if on { library.turnOn(skill) } else { library.turnOff(skill) }
    }

    public func showFolder(of id: SkillRow.ID) {
        guard let skill = skill(id) else { return }
        NSWorkspace.shared.activateFileViewerSelecting([skill.folder.appending(path: "SKILL.md")])
    }

    public func remove(_ id: SkillRow.ID) async -> Bool {
        guard let skill = skill(id) else { return false }
        return await library.remove(skill)
    }

    private func skill(_ id: SkillRow.ID) -> SkillLibrary.Skill? { library.skills.first { Self.id($0) == id } }

    // MARK: Words

    private static func id(_ skill: SkillLibrary.Skill) -> String { skill.folder.path }

    static func row(_ skill: SkillLibrary.Skill) -> SkillRow {
        let status: SkillRow.Status = switch skill.state {
        case .on: .on
        case .off: .off
        case .new, .changed: .review
        case .unusable: .broken
        }
        return SkillRow(id: id(skill), title: skill.title,
                        detail: skill.isBuiltIn ? firstSentence(skill.document?.description ?? "") : "From a folder on this Mac",
                        systemImage: skill.isBuiltIn ? skill.document?.metadata["mference-symbol"] ?? "wand.and.stars" : "doc.text",
                        isBuiltIn: skill.isBuiltIn, status: status)
    }

    static func card(_ skill: SkillLibrary.Skill, tools known: [ToolSpec], staysOff: String?) -> SkillCard {
        guard let document = skill.document else {
            return SkillCard(title: skill.title, summary: "This folder can't be used as a skill.",
                             problems: skill.problems.map(\.message), isBuiltIn: skill.isBuiltIn)
        }
        let author = "Written by its author, not checked by Mference."
        let notice: String? = switch skill.state {
        case .new: "Off until you've looked it over. " + author
        case .changed: "Its files changed since you turned it on, so it's off until you look again. " + author
        default: skill.isBuiltIn ? nil : author
        }
        let summary = [document.description, document.license.map { "Licence: \($0)" }, document.compatibility]
            .compactMap { $0 }.map { ".!?".contains($0.last ?? ".") ? $0 : $0 + "." }.joined(separator: " ")
        let (listed, unknown) = document.tools(known: Set(known.map(\.name)))
        let chips = listed.compactMap { name in known.first { $0.name == name } }.map { spec in
            SkillCard.Tool(spec.title, asks: spec.defaultSetting == .ask || !spec.mayBeAllowed
                               || ToolPermissionPolicy.rule(for: spec.effect, in: .askFirst) == .asks)
        }
        var note = document.allowedTools == nil
            ? ["It doesn't list its tools, so it can only use tools that look, never ones that change or send."]
            : chips.isEmpty ? ["It uses no tools."] : ["It can't use any other tool."]
        note.append("Your chat's permission still applies.")
        if skill.notes.contains(where: { $0.code == .scripts }) {
            note.append("Includes scripts, which Mference doesn't run.")
        }
        if !unknown.isEmpty {
            // Its author wrote these names too.
            let shown = unknown.prefix(5).map { "“\(ToolPresentation.line($0, limit: 60))”" }
                + (unknown.count > 5 ? ["\(unknown.count - 5) more"] : [])
            note.append("Asks for " + shown.formatted(.list(type: .and).locale(Locale(identifier: "en_US")))
                + ", which Mference doesn't have.")
        }
        return SkillCard(title: skill.title, summary: summary, notice: notice, does: document.does,
                         never: document.never, tools: chips, toolNote: note.joined(separator: " "),
                         instructions: document.instructions,
                         files: skill.references.map { ToolPresentation.line($0, limit: 120) }, problems: [staysOff].compactMap { $0 },
                         isOn: skill.state == .on, isBuiltIn: skill.isBuiltIn)
    }

    private static func firstSentence(_ text: String) -> String {
        text.range(of: ". ").map { String(text[..<$0.lowerBound]) } ?? text
    }
}
