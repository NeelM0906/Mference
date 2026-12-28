import Foundation
import Synchronization

/// The newsletters this app session has listed, by id, and what came of the
/// requests to leave them. A card can show, and a call can send, only what is
/// in here: an id stands for one sender and one address, so what the person
/// approves is what is contacted.
final class NewsletterBook: Sendable {
    /// `asked`: subscriptions, and the addresses that took a request.
    private let state = Mutex<(listed: [String: Newsletter], asked: Set<String>)>(([:], []))

    func list(_ newsletters: some Sequence<Newsletter>) {
        state.withLock { state in newsletters.forEach { state.listed[$0.id] = $0 } }
    }

    /// Junk changes, and a new issue can give a sender a new id: every entry of
    /// these addresses is doubted, the ones listed long ago too.
    func markInJunk(_ addresses: Set<String>) {
        state.withLock { state in
            for (id, newsletter) in state.listed where addresses.contains(newsletter.address.lowercased()) {
                state.listed[id]?.doubt = .inJunk
            }
        }
    }

    func newsletter(_ id: String) -> Newsletter? { state.withLock { $0.listed[id] } }

    /// The sender took a request in this session, for this subscription or at
    /// this address: asking again helps nobody.
    func wasAsked(_ newsletter: Newsletter) -> Bool {
        state.withLock { $0.asked.contains(newsletter.subscription) || $0.asked.contains(Self.address(newsletter)) }
    }

    /// For newsletters that are all left at one address: what to hand to
    /// `takeBack` when the sender does not take the request. Nil when all of
    /// them were asked before, so that nothing may be sent.
    func startAsking(_ newsletters: [Newsletter]) -> Set<String>? {
        state.withLock { state in
            let addresses = Set(newsletters.map(Self.address))
            let new = Set(newsletters.map(\.subscription)).subtracting(state.asked)
            guard !new.isEmpty, addresses.isDisjoint(with: state.asked) else { return nil }
            state.asked.formUnion(new.union(addresses))
            return new.union(addresses)
        }
    }

    /// The sender did not take the request: it may be asked again.
    func takeBack(_ started: Set<String>) { state.withLock { $0.asked.subtract(started) } }

    private static func address(_ newsletter: Newsletter) -> String {
        if case .oneClick(let url) = newsletter.way { url.absoluteString } else { newsletter.id }
    }
}
