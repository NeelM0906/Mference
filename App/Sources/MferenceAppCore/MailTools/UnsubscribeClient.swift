import Foundation
import Synchronization

/// Sends the one web request the mail tools make: the standard one-click
/// unsubscribe (RFC 8058). Its text is the same for everyone. It carries no
/// cookies and no sign-in, follows no redirect, and only goes to a public
/// host over https. The address itself comes from the mail and usually names
/// the subscription; that is how the sender knows whom to take off.
struct UnsubscribeClient: Sendable {
    static let body = "List-Unsubscribe=One-Click"

    enum Answer: Sendable, Hashable {
        /// The sender's server took the request. Whether it stops writing is
        /// up to the sender.
        case accepted
        /// It answered, but not with a yes (a redirect counts: the standard
        /// forbids it, and following it could go anywhere).
        case refused(status: Int)
        /// No answer, so nobody knows whether it arrived.
        case unknown
        /// Nothing was sent: the address is not a public https one.
        case notSent
        /// The call stopped or lost permission before the POST.
        case stopped
    }

    private let timeout: TimeInterval
    private let post: (@Sendable (URL) async -> Answer)?
    private let mayReach: @Sendable (URL) async -> Bool

    /// `mayReach`: tests over a server on this Mac pass their own.
    init(timeout: TimeInterval = 20, mayReach: @escaping @Sendable (URL) async -> Bool = {
        await Self.isPublic($0, resolver: HostPolicy.systemResolver)
    }, post: (@Sendable (URL) async -> Answer)? = nil) {
        self.post = post
        self.timeout = timeout
        self.mayReach = mayReach
    }

    /// An https page on the open internet, by its name and by every address
    /// the name leads to.
    static func isPublic(_ url: URL, resolver: @escaping HostPolicy.Resolver) async -> Bool {
        guard url.scheme == "https", UnsubscribeWay.isPublic(url) else { return false }
        return (try? await WebHTTP.requirePublic(url, resolver: resolver)) != nil
    }

    func send(to url: URL, mayStillStart: @Sendable () async -> Bool = { true }) async -> Answer {
        // The certificate check that follows ties the connection to this
        // name, so a name that moves to a local address later gets no request.
        guard await mayReach(url) else { return .notSent }
        let configuration = URLSessionConfiguration.ephemeral
        configuration.httpCookieAcceptPolicy = .never
        configuration.httpShouldSetCookies = false
        configuration.httpCookieStorage = nil
        configuration.urlCache = nil
        configuration.urlCredentialStorage = nil
        configuration.connectionProxyDictionary = [:]
        configuration.timeoutIntervalForRequest = timeout
        configuration.timeoutIntervalForResource = timeout
        let limits = Limits()
        let session = URLSession(configuration: configuration, delegate: limits, delegateQueue: nil)
        defer { session.invalidateAndCancel() }
        var request = URLRequest(url: url)
        request.httpMethod = "POST"
        request.httpBody = Data(Self.body.utf8)
        request.setValue("application/x-www-form-urlencoded", forHTTPHeaderField: "Content-Type")
        // The system would name this app and the person's languages.
        request.setValue("Mozilla/5.0 (Macintosh)", forHTTPHeaderField: "User-Agent")
        request.setValue("en", forHTTPHeaderField: "Accept-Language")
        // DNS can outlast the approval. Once the POST starts, keep its real result.
        guard await mayStillStart(), !Task.isCancelled else { return .stopped }
        if let post { return await post(url) }
        // The answer's text is not read: only whether it said yes.
        guard let (_, response) = try? await session.bytes(for: request),
              let status = (response as? HTTPURLResponse)?.statusCode else {
            return limits.signIn.withLock { $0 }.map { .refused(status: $0) } ?? .unknown
        }
        return (200..<300).contains(status) ? .accepted : .refused(status: status)
    }

    private final class Limits: NSObject, URLSessionTaskDelegate, Sendable {
        func urlSession(_ session: URLSession, task: URLSessionTask, willPerformHTTPRedirection response: HTTPURLResponse,
                        newRequest request: URLRequest) async -> URLRequest? { nil }

        /// The status of an answer that asked for a sign-in.
        let signIn = Mutex<Int?>(nil)

        /// Nothing on this Mac signs in. An answer that asks for it ends the
        /// request: with any other reply the system sends it a second time.
        func urlSession(_ session: URLSession, task: URLSessionTask, didReceive challenge: URLAuthenticationChallenge)
            async -> (URLSession.AuthChallengeDisposition, URLCredential?) {
            switch challenge.protectionSpace.authenticationMethod {
            case NSURLAuthenticationMethodServerTrust: return (.performDefaultHandling, nil)
            // Asked for before the request is sent, and often not needed.
            case NSURLAuthenticationMethodClientCertificate: return (.rejectProtectionSpace, nil)
            default:
                signIn.withLock { $0 = (challenge.failureResponse as? HTTPURLResponse)?.statusCode ?? 401 }
                return (.cancelAuthenticationChallenge, nil)
            }
        }
    }
}
