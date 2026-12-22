import Foundation

/// Session-local word index over explicitly selected snapshots. The owner
/// calls reset on opt-out, private mode, permission loss or session end.
/// Locators are opaque and never used to fetch or discover content.
public actor SelectedRecall {
    private struct Entry {
        let source: SelectedSource
        var index: ExcerptIndex?
    }

    private var entries: [UUID: Entry] = [:]
    private var generation: UInt = 0
    private let beforeIndex: @Sendable (UUID) async -> Void

    public init() {
        beforeIndex = { _ in await Task.yield() }
    }

    // Allows deterministic suspension and reuse checks in model-free tests.
    init(beforeIndex: @escaping @Sendable (UUID) async -> Void) {
        self.beforeIndex = beforeIndex
    }

    /// Replaces the selection. Reuse requires the entire snapshot to agree,
    /// even if a provider reused a revision or changed the partial flag.
    public func prepare(_ sources: [SelectedSource]) async {
        generation &+= 1
        let batch = generation
        guard isCurrent(batch) else { return }
        entries = Self.selection(sources).mapValues { source in
            if let existing = entries[source.id], existing.source == source { return existing }
            return Entry(source: source)
        }

        // Drop revoked entries before suspending. Stage new indexes until the
        // batch succeeds so no query observes a partially built source.
        var additions: [UUID: ExcerptIndex] = [:]
        for source in sources {
            guard let entry = entries[source.id], entry.index == nil else { continue }
            await beforeIndex(source.id)
            guard isCurrent(batch) else { return }
            guard entries[source.id] != nil else { continue }
            var index = ExcerptIndex(title: Self.terms(source.title))
            var remaining = source.text[...]
            for number in 0..<FindText.maxChunksPerFile {
                guard !remaining.isEmpty else { break }
                if number > 0, number.isMultiple(of: 8) { await Task.yield() }
                guard isCurrent(batch) else { return }
                guard entries[source.id] != nil else { break }
                let excerpt = Self.nextExcerpt(in: &remaining)
                for term in Self.terms(excerpt) {
                    index.excerpts[term, default: []].append(number)
                }
            }
            guard isCurrent(batch) else { return }
            additions[source.id] = index
        }
        guard isCurrent(batch) else { return }
        // A search may have narrowed the selection during a yield.
        for (id, index) in additions { entries[id]?.index = index }
    }

    public func reset() {
        generation &+= 1
        entries.removeAll()
    }

    private func isCurrent(_ batch: UInt) -> Bool {
        guard generation == batch else { return false }
        guard !Task.isCancelled else {
            reset()
            return false
        }
        return true
    }

    /// Pass the complete currently authorized selection. A search can evict
    /// snapshots, but only prepare can add them. Return the caller's originals
    /// in relevance order, preserving citation order on ties.
    public func search(_ query: String, in sources: [SelectedSource]) -> [SelectedSource] {
        let selection = Self.selection(sources)
        entries = entries.filter { selection[$0.key] == $0.value.source }
        guard !Task.isCancelled, !entries.isEmpty else { return [] }
        let terms = Self.terms(query)
        guard !terms.isEmpty else { return [] }
        var matches: [(source: SelectedSource, score: (Int, Int))] = []
        for source in sources {
            guard !Task.isCancelled else { return [] }
            guard let index = entries[source.id]?.index else { continue }
            let score = index.score(terms)
            if score.0 > 0 { matches.append((source, score)) }
        }
        matches.sort { $0.score > $1.score }
        return Task.isCancelled ? [] : matches.map(\.source)
    }

    // A repeated ID has no unambiguous citation or revision.
    private static func selection(_ sources: [SelectedSource]) -> [UUID: SelectedSource] {
        Dictionary(grouping: sources, by: \.id).compactMapValues { $0.count == 1 ? $0.first : nil }
    }

    private static func terms(_ text: String) -> Set<String> {
        Set(FindText.queryWords(NoteSearch.fold(text).replacingOccurrences(of: "-", with: " ")))
    }

    // Use Find's size limits but consume one window at a time so reset and
    // cancellation don't wait for a whole transcript to be split. Overlap
    // complete words where there are spaces near the boundary.
    private static func nextExcerpt(in text: inout Substring) -> String {
        let window = text.prefix(FindText.chunkCharacters)
        if window.endIndex < text.endIndex {
            let tail = window.suffix(FindText.chunkOverlap)
            if let first = tail.firstIndex(where: \.isWhitespace),
               let last = tail.lastIndex(where: \.isWhitespace) {
                text = text[text.index(after: first)...]
                return String(window[..<last])
            }
        }
        text = text[window.endIndex...]
        return String(window)
    }

    private struct ExcerptIndex {
        let title: Set<String>
        var excerpts: [String: [Int]] = [:]

        // Count distinct terms in the title plus the best single excerpt.
        // Repetition and overlapping chunks cannot inflate relevance.
        func score(_ terms: Set<String>) -> (Int, Int) {
            let titleHits = terms.intersection(title).count
            var counts: [Int: Int] = [:]
            for term in terms where !title.contains(term) {
                guard let numbers = excerpts[term] else { continue }
                for number in numbers { counts[number, default: 0] += 1 }
            }
            return (titleHits + (counts.values.max() ?? 0), titleHits)
        }
    }
}
