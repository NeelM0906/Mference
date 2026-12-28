import Foundation
import MCP
import Network
import Security
import Synchronization

/// Signing in to a connection in the person's own browser. Mference never
/// sees the password: the service sends the browser back to a port on this
/// Mac with a code, which is exchanged for a token kept in the Keychain.
enum ConnectionSignIn {
    /// Whether signing in, or signing in again for more, can change what the
    /// service refused. A plain 403 says that it is not allowed at all.
    static func canAnswer(_ status: Int, _ challenge: String?) -> Bool {
        status == 401 || status == 403 && challenge?.lowercased().contains("insufficient_scope") == true
    }

    /// Signs in only when `browser` is given: a call in a chat never opens
    /// one, it says that the person has to sign in.
    ///
    /// - `mayGoOut` is asked before every request. False in Offline mode.
    /// - `asked` hears what the service wants a sign-in for.
    /// - `first` is what it wanted before: signing in answers that, also when
    ///   the service takes this line's first requests without a sign-in.
    static func authorizer(for endpoint: URL, tokens: any OAuthTokenStorage, browser: ConnectionBrowser?,
                           first: HTTPAuthorizationChallenge? = nil,
                           mayGoOut: @escaping @Sendable () async -> Bool = { true },
                           asked: @escaping @Sendable (HTTPAuthorizationChallenge) async -> Void = { _ in })
        -> any HTTPClientAuthorizer {
        // Not used without a browser, but the SDK checks its form.
        let back = browser?.back ?? URL(string: "http://127.0.0.1:1/callback")!
        var configuration = OAuthConfiguration.authorizationCode(
            authentication: .dynamicRegistration, redirectURI: back, delegate: browser ?? ConnectionBrowser.none)
        configuration.clientName = "Mference"
        configuration.applicationType = .native
        let authorizer = OAuthAuthorizer(configuration: configuration, tokenStorage: tokens)
        let inner: any HTTPClientAuthorizer = browser == nil
            ? Quiet(authorizer: authorizer, tokens: tokens, endpoint: endpoint) : authorizer
        return Gate(inner: inner, first: first, mayGoOut: mayGoOut, asked: asked)
    }

    /// Stands before every request of a line.
    private final class Gate: HTTPClientAuthorizer {
        let inner: any HTTPClientAuthorizer
        let first: Mutex<HTTPAuthorizationChallenge?>
        let mayGoOut: @Sendable () async -> Bool
        let asked: @Sendable (HTTPAuthorizationChallenge) async -> Void

        init(inner: any HTTPClientAuthorizer, first: HTTPAuthorizationChallenge?,
             mayGoOut: @escaping @Sendable () async -> Bool,
             asked: @escaping @Sendable (HTTPAuthorizationChallenge) async -> Void) {
            self.inner = inner
            self.first = Mutex(first)
            self.mayGoOut = mayGoOut
            self.asked = asked
        }

        var maximumAuthorizationAttempts: Int { inner.maximumAuthorizationAttempts }

        func prepare(for endpoint: URL, session: URLSession) async throws {
            guard await mayGoOut() else { throw ConnectionFailure.offline }
            let waiting = first.withLock { first in
                defer { first = nil }
                return first
            }
            if let waiting {
                // One it can't answer says nothing about this request.
                _ = try await inner.handleChallenge(waiting, session: session)
                guard await mayGoOut() else { throw ConnectionFailure.offline }
            }
            try await inner.prepare(for: endpoint, session: session)
        }

        func authorizationHeaders(for url: URL, method: String) async throws -> [String: String] {
            let headers = try await inner.authorizationHeaders(for: url, method: method)
            guard await mayGoOut() else { throw ConnectionFailure.offline }
            return headers
        }

        func handleChallenge(_ challenge: HTTPAuthorizationChallenge, session: URLSession) async throws -> HTTPChallengeResult {
            guard await mayGoOut() else { throw ConnectionFailure.offline }
            await asked(challenge)
            return try await inner.handleChallenge(challenge, session: session)
        }

        func didReceiveResponse(headers: [String: String], for url: URL) async {
            await inner.didReceiveResponse(headers: headers, for: url)
        }
    }

    /// Renews a sign-in the person has. Without one it asks nobody: the
    /// service's sign-in server hears of Mference when they press Sign in.
    private struct Quiet: HTTPClientAuthorizer {
        let authorizer: OAuthAuthorizer
        let tokens: any OAuthTokenStorage
        let endpoint: URL

        var maximumAuthorizationAttempts: Int { 1 }
        func prepare(for endpoint: URL, session: URLSession) async throws {
            try await authorizer.prepare(for: endpoint, session: session)
        }

        func authorizationHeaders(for url: URL, method: String) async throws -> [String: String] {
            try await authorizer.authorizationHeaders(for: url, method: method)
        }

        func handleChallenge(_ challenge: HTTPAuthorizationChallenge, session: URLSession) async throws -> HTTPChallengeResult {
            guard try await tokens.load(for: endpoint) != nil else { throw ConnectionFailure.signIn }
            do {
                return try await authorizer.handleChallenge(challenge, session: session)
            } catch is OAuthAuthorizationError {
                // The sign-in ran out, or does not cover this.
                throw ConnectionFailure.signIn
            }
        }

        func didReceiveResponse(headers: [String: String], for url: URL) async {
            await authorizer.didReceiveResponse(headers: headers, for: url)
        }
    }
}

/// Opens the sign-in page and waits for the browser to come back.
final class ConnectionBrowser: OAuthAuthorizationDelegate {
    let back: URL
    private let callback: LoopbackCallback?
    private let open: @Sendable (URL) async -> Bool
    private let patience: Duration
    private let mayGoOut: @Sendable () async -> Bool

    /// Refuses: for calls that may not open a browser.
    static let none = ConnectionBrowser(back: URL(string: "http://127.0.0.1:1/callback")!, callback: nil,
                                        open: { _ in false }, patience: .zero, mayGoOut: { false })

    private init(back: URL, callback: LoopbackCallback?, open: @escaping @Sendable (URL) async -> Bool, patience: Duration,
                 mayGoOut: @escaping @Sendable () async -> Bool) {
        self.back = back
        self.callback = callback
        self.open = open
        self.patience = patience
        self.mayGoOut = mayGoOut
    }

    /// The port is taken before the sign-in starts, as the service is told it.
    static func start(patience: Duration = .seconds(300), mayGoOut: @escaping @Sendable () async -> Bool = { true },
                      open: @escaping @Sendable (URL) async -> Bool) async throws -> ConnectionBrowser {
        let callback = try await LoopbackCallback.start()
        return ConnectionBrowser(back: callback.address, callback: callback, open: open, patience: patience,
                                 mayGoOut: mayGoOut)
    }

    func stop() { callback?.stop() }

    func presentAuthorizationURL(_ url: URL, redirectURI: URL) async throws -> URL {
        guard let callback else { throw ConnectionFailure.signIn }
        func item(_ name: String, of url: URL) -> String? {
            URLComponents(url: url, resolvingAgainstBaseURL: false)?.queryItems?.first { $0.name == name }?.value
        }
        guard let state = item("state", of: url) else {
            throw ConnectionFailure.signInEnded("The sign-in page could not be opened.")
        }
        callback.expect(state: state)
        guard await mayGoOut() else { throw ConnectionFailure.offline }
        guard url.scheme == "https", await open(url) else {
            throw ConnectionFailure.signInEnded("The sign-in page could not be opened.")
        }
        let patience = patience
        let answer = try await withThrowingTaskGroup(of: URL.self) { group in
            group.addTask { try await callback.answer() }
            group.addTask {
                try await Task.sleep(for: patience)
                throw ConnectionFailure.signInEnded("Signing in took too long.")
            }
            defer { group.cancelAll() }
            return try await group.next()!
        }
        // The answer is exchanged for a token next, by a request of its own.
        guard await mayGoOut() else { throw ConnectionFailure.offline }
        if let error = item("error", of: answer) {
            throw ConnectionFailure.signInEnded(error == "access_denied" ? "You did not allow it in the browser."
                : "The service refused: " + ToolPresentation.line(error, limit: 80) + ".")
        }
        return answer
    }
}

/// Waits on 127.0.0.1 for the one request the browser makes after signing in.
/// Only a request with the `state` of this sign-in is it: any page or program
/// on this Mac can call the port.
final class LoopbackCallback: Sendable {
    let address: URL
    private let state: Expected
    private let listener: NWListener
    private let answers: AsyncStream<URL>
    private static let queue = DispatchQueue(label: "connection.sign-in")

    private final class Expected: Sendable {
        let state = Mutex<String?>(nil)

        func matches(_ url: URL) -> Bool {
            let given = URLComponents(url: url, resolvingAgainstBaseURL: false)?.queryItems?.filter { $0.name == "state" }
            return state.withLock { $0 != nil && given?.count == 1 && given?.first?.value == $0 }
        }
    }

    private init(listener: NWListener, address: URL, answers: AsyncStream<URL>, state: Expected) {
        self.state = state
        self.listener = listener
        self.address = address
        self.answers = answers
    }

    static func start() async throws -> LoopbackCallback {
        let parameters = NWParameters.tcp
        // This Mac only: nothing on the network can reach the port.
        parameters.requiredLocalEndpoint = .hostPort(host: "127.0.0.1", port: .any)
        let listener = try NWListener(using: parameters)
        let (answers, found) = AsyncStream<URL>.makeStream(bufferingPolicy: .bufferingOldest(1))
        let ready = AsyncStream<NWEndpoint.Port?>.makeStream(), expected = Expected()
        listener.stateUpdateHandler = { state in
            switch state {
            case .ready: ready.continuation.yield(listener.port)
            case .failed, .cancelled:
                ready.continuation.yield(nil)
                found.finish()
            default: break
            }
        }
        listener.newConnectionHandler = { connection in
            connection.start(queue: queue)
            read(connection, Data()) { target in
                let port = listener.port?.rawValue ?? 0
                let url = (target.hasPrefix("/callback?") ? URL(string: "http://127.0.0.1:\(port)" + target) : nil)
                    .flatMap { expected.matches($0) ? $0 : nil }
                let words = url == nil ? "Nothing is here." : "You can close this page and go back to Mference."
                let page = "<!doctype html><meta charset=\"utf-8\"><title>Mference</title><p>\(words)</p>"
                let head = "HTTP/1.1 \(url == nil ? "404 Not Found" : "200 OK")\r\nContent-Type: text/html; charset=utf-8\r\n"
                    + "Content-Length: \(page.utf8.count)\r\nReferrer-Policy: no-referrer\r\nConnection: close\r\n\r\n"
                connection.send(content: Data((head + page).utf8), completion: .contentProcessed { _ in connection.cancel() })
                if let url { found.yield(url) }
            }
        }
        listener.start(queue: queue)
        var states = ready.stream.makeAsyncIterator()
        guard let port = await states.next() ?? nil,
              let address = URL(string: "http://127.0.0.1:\(port.rawValue)/callback") else {
            listener.cancel()
            throw ConnectionFailure.signInEnded("Mference could not wait for the browser.")
        }
        return LoopbackCallback(listener: listener, address: address, answers: answers, state: expected)
    }

    /// The path a GET asks for, once its first line is there.
    private static func read(_ connection: NWConnection, _ start: Data, then: @escaping @Sendable (String) -> Void) {
        connection.receive(minimumIncompleteLength: 1, maximumLength: 8_192) { data, _, isComplete, error in
            let all = start + (data ?? Data())
            if let end = all.range(of: Data("\r\n".utf8)) {
                let words = String(decoding: all[..<end.lowerBound], as: UTF8.self).split(separator: " ")
                then(words.count == 3 && words[0] == "GET" ? String(words[1]) : "")
            } else if error == nil, !isComplete, all.count < 8_192 {
                read(connection, all, then: then)
            } else {
                connection.cancel()
            }
        }
    }

    func expect(state wanted: String) { state.state.withLock { $0 = wanted } }

    func answer() async throws -> URL {
        for await url in answers { return url }
        throw CancellationError()
    }

    func stop() { listener.cancel() }

    deinit { listener.cancel() }
}

/// A connection's token in the login Keychain, by the connection's id. The
/// SDK's own storage needs a signing entitlement the app does not have.
struct KeychainTokens: OAuthTokenStorage {
    let connection: UUID
    var service = (Bundle.main.bundleIdentifier ?? "ai.mference.app") + ".connections"

    private var item: [String: Any] {
        [kSecClass as String: kSecClassGenericPassword, kSecAttrService as String: service,
         kSecAttrAccount as String: connection.uuidString]
    }

    func load(for resource: URL) async throws -> OAuthAccessToken? {
        var query = item, found: CFTypeRef?
        query[kSecReturnData as String] = true
        guard SecItemCopyMatching(query as CFDictionary, &found) == errSecSuccess, let data = found as? Data
        else { return nil }
        return try? JSONDecoder().decode(OAuthAccessToken.self, from: data)
    }

    func save(_ token: OAuthAccessToken, for resource: URL) async throws {
        let data = try JSONEncoder().encode(token)
        var status = SecItemUpdate(item as CFDictionary, [kSecValueData as String: data] as CFDictionary)
        if status == errSecItemNotFound {
            var entry = item
            entry[kSecValueData as String] = data
            entry[kSecAttrAccessible as String] = kSecAttrAccessibleWhenUnlockedThisDeviceOnly
            entry[kSecAttrLabel as String] = "Mference connection"
            status = SecItemAdd(entry as CFDictionary, nil)
        }
        guard status == errSecSuccess else {
            throw ConnectionFailure.signInEnded("The Keychain did not keep the sign-in.")
        }
    }

    func clear(for resource: URL) async throws {
        let status = SecItemDelete(item as CFDictionary)
        guard status == errSecSuccess || status == errSecItemNotFound else {
            throw ConnectionFailure.signInEnded("The Keychain did not delete the sign-in.")
        }
    }
}
