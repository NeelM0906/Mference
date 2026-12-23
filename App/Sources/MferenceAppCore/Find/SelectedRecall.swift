import Foundation

/// Session-local word index over explicitly selected snapshots. The owner
/// calls reset on opt-out, private mode, permission loss or session end.
/// Locators are opaque and never used to fetch or discover content.
public actor SelectedRecall {
    private struct Entry {
        let source: SelectedSource
        var index: ExcerptIndex?
    }

    // The review window supplies at most 32,000 characters. Budget bytes
    // across all fields too, including titles and multi-scalar characters.
    static let maxSelectionBytes = 256 * 1024
    static let maxQueryBytes = 8 * 1024

    private var entries: [UUID: Entry] = [:]
    private var generation: UInt64 = 0
    private let beforeIndex: @Sendable (UUID) async -> Void

    public init() {
        beforeIndex = { _ in await Task.yield() }
    }

    // Allows deterministic suspension and reuse checks in model-free tests.
    init(beforeIndex: @escaping @Sendable (UUID) async -> Void) {
        self.beforeIndex = beforeIndex
    }

    /// Before validation, retain only completed indexes for exact snapshots.
    /// Advance even on cancellation so older work cannot restore removals.
    /// Use a newer version for prepare or reset after validation.
    public func prune(to sources: [SelectedSource], version: UInt64) {
        guard advance(to: version) else { return }
        let selection = Self.selection(sources)
        entries = entries.filter { $0.value.index != nil && selection[$0.key] == $0.value.source }
    }

    /// Replaces the full authorized selection. For independently scheduled
    /// calls, assign a strictly increasing version starting at 1 before
    /// spawning each prune, prepare or reset and pass the final version to searches.
    /// Omit versions only when the caller serializes the operations.
    public func prepare(_ sources: [SelectedSource], version: UInt64? = nil) async {
        guard advance(to: version) else { return }
        let batch = generation
        guard isCurrent(batch) else { return }
        entries = Self.selection(sources).mapValues { source in
            if let existing = entries[source.id], existing.source == source { return existing }
            return Entry(source: source)
        }
        guard !entries.isEmpty else { return }

        // Drop revoked entries before suspending. Stage new indexes until
        // the entire batch succeeds.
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

    public func reset(version: UInt64? = nil) {
        guard advance(to: version) else { return }
        entries.removeAll()
    }

    private func advance(to version: UInt64?) -> Bool {
        if let version, version <= generation { return false }
        generation = version ?? (generation &+ 1)
        return true
    }

    private func isCurrent(_ batch: UInt64) -> Bool {
        guard generation == batch else { return false }
        guard !Task.isCancelled else {
            // Don't consume a version reserved by the caller for its next
            // selection. Superseded batches never clear a newer generation.
            entries.removeAll()
            return false
        }
        return true
    }

    /// Pass the complete currently authorized selection. A search can evict
    /// snapshots, but only prepare can add them. Return the caller's originals
    /// in relevance order, preserving citation order on ties.
    public func search(_ query: String, in sources: [SelectedSource],
                       version: UInt64? = nil) -> [SelectedSource] {
        // Check before pruning. An old scope must not evict newer entries.
        guard !Task.isCancelled, version == nil || version == generation else { return [] }
        let selection = Self.selection(sources)
        entries = entries.filter { selection[$0.key] == $0.value.source }
        guard !Task.isCancelled, !entries.isEmpty, entries.values.allSatisfy({ $0.index != nil }),
              query.utf8.count <= Self.maxQueryBytes else { return [] }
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

    // Never silently truncate a snapshot or index a prefix of a selection.
    // A repeated ID has no unambiguous citation or revision.
    static func fits(_ sources: [SelectedSource]) -> Bool {
        guard sources.count <= ChatAttachmentReader.maxAttachments else { return false }
        var remaining = maxSelectionBytes
        for source in sources {
            for field in [source.title, source.locator, source.text, source.revision] {
                let bytes = field.utf8.count
                guard bytes <= remaining else { return false }
                remaining -= bytes
            }
        }
        return true
    }

    private static func selection(_ sources: [SelectedSource]) -> [UUID: SelectedSource] {
        guard fits(sources) else { return [:] }
        return Dictionary(grouping: sources, by: \.id).compactMapValues { $0.count == 1 ? $0.first : nil }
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
