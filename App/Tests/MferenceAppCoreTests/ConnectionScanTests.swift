import Foundation
import Testing

/// Keep connection setup confined to the MCP transport and the browser
/// sign-in the person starts. This checks the app's Swift, not SDK internals.
@Suite struct ConnectionScanTests {
    static let opening = try! NSRegularExpression(pattern: #"""
        \b(?: NSWorkspace\.shared\.open\( | URLSession\( | URLSession\.shared | NWConnection\( | NWListener\( | NWBrowser\( | NetworkConnection\b
            | NWPathMonitor\( | getaddrinfo\( | CFStreamCreate | NSURLConnection | WKWebView\( | WebPage\( | AsyncImage\(
            | SPUUpdater\( | SPUStandardUpdaterController\( | NSAppleScript\( | NSUserAppleScriptTask | OSAScript\(
            | download(?:AndLoad|IfNeeded)\w*\( | Process\(\) | posix_spawnp?\( | popen\( | execvp?e?\(
            | openApplication\( | NSXPCConnection\( )
        | (?: Darwin\. | (?<![\w.]) )(?: socket | system )\(
        """#, options: .allowCommentsAndWhitespace)

    static func opens(_ text: String) -> Bool {
        opening.firstMatch(in: text, range: NSRange(text.startIndex..., in: text)) != nil
    }

    @Test func onlyTheTransportAndSignInOpenConnections() throws {
        let app = URL(filePath: #filePath).deletingLastPathComponent().deletingLastPathComponent()
            .deletingLastPathComponent()
        let core = app.appending(path: "Sources/MferenceAppCore/MCP")
        let ui = app.appending(path: "Sources/MferenceAppUI")
        let files = try FileManager.default.contentsOfDirectory(at: core, includingPropertiesForKeys: nil)
            .filter { $0.pathExtension == "swift" }
        let views = try FileManager.default.contentsOfDirectory(at: ui.appending(path: "Skills"), includingPropertiesForKeys: nil)
            .filter { $0.lastPathComponent.contains("Connections") && $0.pathExtension == "swift" }
        #expect(!views.isEmpty)
        var opened: Set<String> = []
        for file in files + views {
            let source = try String(contentsOf: file, encoding: .utf8)
            let code = source.split(separator: "\n").filter { !$0.drop(while: \.isWhitespace).hasPrefix("//") }
                .joined(separator: "\n")
            if Self.opens(code) { opened.insert(file.lastPathComponent) }
        }
        #expect(opened == [
            "ConnectionLibrary.swift",   // Opens the sign-in page only on request.
            "ConnectionSignIn.swift",    // Waits for the OAuth callback on loopback.
            "ConnectionTransport.swift", // Discovery, authentication and approved tool calls.
        ])
    }
}
