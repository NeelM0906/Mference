import Foundation
import Observation

/// The Skills board's content, for previews and snapshots.
@Observable
public final class PreviewSkillsPage: SkillsPage {
    public var rows: [SkillRow]
    public var cards: [SkillRow.ID: SkillCard]

    public init(rows: [SkillRow] = PreviewSkillsPage.boardRows,
                cards: [SkillRow.ID: SkillCard] = PreviewSkillsPage.boardCards) {
        self.rows = rows
        self.cards = cards
    }

    public func card(for id: SkillRow.ID) -> SkillCard? { cards[id] }
    public func refresh() async {}
    public func add(_ folder: URL) async -> Result<SkillRow.ID, SkillAddError> {
        .failure(SkillAddError(["There is no file named SKILL.md in this folder."]))
    }

    public func setOn(_ on: Bool, for id: SkillRow.ID) {
        guard let index = rows.firstIndex(where: { $0.id == id }) else { return }
        rows[index].status = on ? .on : .off
        cards[id]?.isOn = on
    }

    public func showFolder(of id: SkillRow.ID) {}

    public func remove(_ id: SkillRow.ID) async -> Bool {
        rows.removeAll { $0.id == id }
        return true
    }

    public static let boardRows = [
        SkillRow(id: "unsubscribe", title: "Unsubscribe", detail: "Leave the newsletters you pick",
                 systemImage: "envelope", isBuiltIn: true, status: .on),
        SkillRow(id: "unpay", title: "Unpay", detail: "Find what you pay for every month",
                 systemImage: "creditcard", isBuiltIn: true, status: .on),
        SkillRow(id: "leak-check", title: "Leak check", detail: "Compare your services with known breaches",
                 systemImage: "lock", isBuiltIn: true, status: .on),
        SkillRow(id: "market-data", title: "Market data", detail: "Prices over time, as a table",
                 systemImage: "chart.bar", isBuiltIn: true, status: .off),
        SkillRow(id: "weekly-review", title: "Weekly review", detail: "From a folder on this Mac",
                 systemImage: "doc.text", isBuiltIn: false, status: .review),
        SkillRow(id: "trip-packing", title: "Trip packing", detail: "From a folder on this Mac",
                 systemImage: "doc.text", isBuiltIn: false, status: .on),
    ]

    public static let boardCards = [
        "weekly-review": SkillCard(
            title: "Weekly review",
            summary: "Looks over your week and drafts a short summary. Licence: MIT.",
            notice: "Off until you've looked it over. Written by its author, not checked by Mference.",
            does: ["Reads this week's events", "Reads your notes from this week", "Creates one summary note"],
            never: ["Changes your calendar", "Sends anything"],
            tools: [.init("Find events"), .init("Search your files"), .init("Create a note", asks: true)],
            toolNote: "It can't use any other tool. Your chat's permission still applies. Includes scripts, which "
                + "Mference doesn't run. Asks for “git”, which Mference doesn't have.",
            instructions: """
                1. Find the events from Monday to today.
                2. Search the notes folder for notes changed this week.
                3. List what was finished, what moved and what is waiting.
                4. Offer to save the list as a note titled “Week in review”.
                """,
            files: ["references/headings.md"]),
        "trip-packing": SkillCard(
            title: "Trip packing", summary: "Makes a packing list for a trip. Licence: MIT.",
            notice: "Written by its author, not checked by Mference.",
            tools: [.init("Find events")], toolNote: "It can't use any other tool. Your chat's permission still applies.",
            instructions: "Find the trip, then list what to pack.", isOn: true),
    ]
}
