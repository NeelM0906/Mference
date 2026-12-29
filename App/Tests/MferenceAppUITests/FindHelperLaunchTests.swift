import AppKit
import CoreText
import MferenceAppCore
import Testing

/// Find's reading helpers are copies of the app's own executable. Without a
/// policy of their own, reading a PDF causes PDFKit to register the bundled
/// helper in the Dock as an extra copy of Mference (two on a 10-core Mac).
@Suite struct FindHelperLaunchTests {
    private final class Anchor {}

    private static func makeProbeBundle(in folder: URL) throws -> (executable: URL, identifier: String) {
        let files = FileManager.default
        let products = Bundle(for: Anchor.self).bundleURL.deletingLastPathComponent()
        let built = products.appending(path: "MferenceMac")
        try #require(files.isExecutableFile(atPath: built.path), "swift test builds MferenceMac beside the tests")

        let contents = folder.appending(path: "Probe.app/Contents")
        let directory = contents.appending(path: "MacOS")
        try files.createDirectory(at: directory, withIntermediateDirectories: true)
        let executable = directory.appending(path: "MferenceMac")
        try files.copyItem(at: built, to: executable)
        // The debug executable finds its frameworks beside itself.
        try files.createSymbolicLink(at: directory.appending(path: "Sparkle.framework"),
                                     withDestinationURL: products.appending(path: "Sparkle.framework"))
        let identifier = "ai.mference.tests.find-helper.\(UUID().uuidString)"
        let info = ["CFBundleIdentifier": identifier, "CFBundleExecutable": "MferenceMac",
                    "CFBundleName": "Probe", "CFBundlePackageType": "APPL"]
        try PropertyListSerialization.data(fromPropertyList: info, format: .xml, options: 0)
            .write(to: contents.appending(path: "Info.plist"))
        return (executable, identifier)
    }

    /// Writes a synthetic one-page text PDF in-process (no OCR or model):
    /// `PDFDocument` is the real trigger that previously promoted the worker
    /// to a foreground app in the Dock.
    private static func writePDF(text: String, to url: URL) throws {
        var box = CGRect(x: 0, y: 0, width: 612, height: 792)
        let context = try #require(CGContext(url as CFURL, mediaBox: &box, nil))
        context.beginPDFPage(nil)
        let line = CTLineCreateWithAttributedString(NSAttributedString(
            string: text, attributes: [.font: NSFont.systemFont(ofSize: 12)]))
        context.textPosition = CGPoint(x: 72, y: 720)
        CTLineDraw(line, context)
        context.endPDFPage()
        context.closePDF()
    }

    /// Runs the built executable, in helper mode only, from a throwaway
    /// bundle: only a bundled executable registers as an app by default.
    @Test func theReadingHelperIsNeverASecondAppInTheDock() async throws {
        let files = FileManager.default
        let folder = files.temporaryDirectory.appending(path: "find-helper-\(UUID().uuidString)")
        defer { try? files.removeItem(at: folder) }
        let (executable, identifier) = try Self.makeProbeBundle(in: folder)
        let pdf = folder.appending(path: "note.pdf")
        try Self.writePDF(text: "Tomatoes by the south wall.", to: pdf)

        let helper = HelperFindExtractor(executable: executable)
        let read = await helper.extract(pdf, kind: .pdf,
                                        options: FindExtractOptions(ocr: false, media: false, prepareMedia: false))
        _ = await eventually { !NSRunningApplication.runningApplications(withBundleIdentifier: identifier).isEmpty }
        let policies = NSRunningApplication.runningApplications(withBundleIdentifier: identifier)
            .map(\.activationPolicy)
        await helper.shutdown()

        guard case .text(let passages) = read else {
            Issue.record("The helper did not read the PDF: \(read)")
            return
        }
        #expect(passages.contains { $0.text.contains("Tomatoes") })
        // Empty would mean the helper never claimed a policy, and `.regular`
        // would mean PDFKit promoted it to a second Dock app.
        #expect(policies == [.prohibited])
        #expect(await eventually {
            NSRunningApplication.runningApplications(withBundleIdentifier: identifier).isEmpty
        })
    }
}
