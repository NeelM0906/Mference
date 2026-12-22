import Foundation
import Observation

/// A single scripted question. No Chat runner, recipient, or write tool is
/// involved. Only Save and Forget can change the local example archive.
@MainActor @Observable
public final class PricingFlow {
    private let store: PricingDraftStore
    private let originals: [PricingSource]
    public private(set) var sources: [PricingSource]
    public private(set) var selected: [PricingSource] = []
    public private(set) var review: [PricingSource] = []
    public private(set) var savedSources: [PricingSource] = []
    public private(set) var choice: PricingSource.Kind?
    public private(set) var message: String?
    public private(set) var hasSavedDraft: Bool
    public var body = "" {
        didSet { if oldValue != body { message = nil } }
    }
    private var originalBody = ""
    private var savedBody: String?

    public convenience init(store: PricingDraftStore = .standard) {
        self.init(sources: PricingExample.sources, store: store)
    }

    // Tests can simulate missing or revised inputs without changing the fixture.
    package init(sources: [PricingSource], store: PricingDraftStore) {
        self.store = store
        hasSavedDraft = store.hasFile
        // Ambiguous slots have no usable citation. Keep one deterministic
        // ordering even when the sheet was picked first.
        let ordered = PricingSource.Kind.allCases.compactMap { kind -> PricingSource? in
            let matches = sources.filter { $0.id == kind }
            return matches.count == 1 ? matches.first : nil
        }
        originals = ordered
        self.sources = ordered
    }

    public var isPrivate: Bool { !store.allowsSaving }
    public var canRestore: Bool { sources != originals }
    public var canCompare: Bool {
        selected.count == 2 && selected.allSatisfy { source in
            (source.cents ?? -1) >= 0 &&
                [source.quote, source.title, source.revision, source.date, source.locator].allSatisfy {
                    !$0.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty
                }
        }
    }
    public var hasEdits: Bool { choice != nil && body != originalBody }
    public var isSaved: Bool { savedBody == body && choice != nil }
    public var canSave: Bool {
        !isPrivate && !isSaved && choice != nil && !body.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty
    }

    public func toggle(_ source: PricingSource) {
        guard sources.contains(source) else { return }
        clearReview()
        if selected.contains(source) {
            selected.removeAll { $0 == source }
        } else {
            selected = sources.filter { $0 == source || selected.contains($0) }
        }
    }

    public func compare() {
        guard review.isEmpty else { return }
        guard canCompare else {
            message = "Choose a meeting and a sheet row with readable prices."
            return
        }
        let price = EvidenceReview.Field(subject: "Cedar", property: "USD per seat")
        let facts = selected.enumerated().map { index, source in
            EvidenceReview.Fact(price, .value(source.amount), source: index + 1)
        }
        let evidence = EvidenceReview(required: [price], facts: facts)
        guard evidence.check([price: .init(.conflict, [1, 2])]) == .accept else {
            message = "The prices agree. There is no conflict to resolve."
            return
        }
        review = selected
        message = nil
    }

    public var priceChange: String? {
        guard review.count == 2, let meeting = review[0].cents, let row = review[1].cents else { return nil }
        let difference = PricingSource.dollars(abs(row - meeting))
        return "The sheet lists \(difference) \(row > meeting ? "more" : "less") per seat."
    }

    public func choose(_ source: PricingSource) {
        guard review.contains(source), choice != source.id else { return }
        choice = source.id
        savedBody = nil
        let dateQuestion = review.last?.effectiveDate.map { "Does the \($0) effective date still apply?" }
            ?? "Could you confirm the effective date?"
        body = """
        Hi team,

        The meeting and the pricing sheet disagree. I suggest we use \(source.amount) per seat for Cedar, based on \(source.title) (\(source.date), \(source.locator)). \(dateQuestion)
        """
        originalBody = body
        message = nil
    }

    /// A narrow check for the scripted price. Matching it cannot establish
    /// that other statements added by the user are supported.
    public var priceWarning: String? {
        guard let chosen = review.first(where: { $0.id == choice }) else { return nil }
        let prices = body.matches(of: /\$[0-9]+(?:[.,][0-9]+)*/)
        guard prices.count != 1 || prices.first.map({ String($0.output) }) != chosen.amount else { return nil }
        return "Check the draft price. The selected source lists \(chosen.amount) per seat."
    }

    public func save() {
        guard canSave, let choice else { return }
        do {
            try store.save(PricingDraft(sources: review, choice: choice, body: body))
            hasSavedDraft = true
            savedBody = body
            originalBody = body
            message = "Draft and excerpts saved on this Mac. Nothing sent."
        } catch {
            message = "Couldn’t save the draft. Your edits are still here. Try again."
        }
    }

    public func reopen() {
        guard !isPrivate else { return }
        // A previous successful save is no longer evidence if the file has
        // disappeared, changed or become unreadable. Keep the edit for retry.
        savedBody = nil
        do {
            guard let draft = try store.load() else {
                hasSavedDraft = false
                message = "The saved draft is unavailable."
                return
            }
            guard draft.sources.map(\.id) == [.meeting, .row],
                  !draft.body.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty else {
                message = "The saved draft is incomplete."
                return
            }
            cancel()
            hasSavedDraft = true
            body = draft.body
            originalBody = body
            guard sources == draft.sources else {
                savedSources = draft.sources
                message = sources.count < 2
                    ? "Access revoked or unavailable. Only the saved draft and excerpts remain."
                    : "A source changed. These are saved excerpts. Compare the current sources again."
                return
            }
            selected = sources
            compare()
            guard !review.isEmpty else {
                savedSources = draft.sources
                return
            }
            choice = draft.choice
            savedBody = body
            message = "Reopened the unsent draft. Both excerpts still match."
        } catch {
            message = "Couldn’t read the saved draft. Retry or forget the local copy."
        }
    }

    public func revoke(_ source: PricingSource) {
        guard sources.contains(source) else { return }
        sources.removeAll { $0 == source }
        selected.removeAll { $0 == source }
        clearReview()
        message = hasSavedDraft
            ? "Access revoked for this example. The saved copy remains until you forget it."
            : "Access revoked for this example."
    }

    public func restore() {
        guard canRestore else { return }
        sources = originals
        cancel()
    }

    public func forget() {
        guard !isPrivate else { return }
        do {
            try store.forget()
            hasSavedDraft = false
            cancel()
            message = "Removed the local draft and its saved excerpts."
        } catch {
            message = "Couldn’t remove the saved draft. Try again."
        }
    }

    public func cancel() {
        selected = []
        clearReview()
    }

    private func clearReview() {
        review = []
        savedSources = []
        choice = nil
        body = ""
        originalBody = ""
        savedBody = nil
        message = nil
    }
}
