import Darwin
import Foundation

/// One explicitly saved, unsent example. Excerpts travel with the edit so
/// reopening can compare them to today's sources without teaching Memory.
public struct PricingDraftStore: Sendable {
    private let url: URL?

    public static var standard: Self {
        Self(url: AppStorageLocation.applicationSupport.appending(path: "PricingExampleDraft.json"))
    }

    public init(url: URL) {
        self.url = url.isFileURL ? url : nil
    }

    /// No path to an existing draft and no way to create one.
    public static let privateSession = Self()
    private init() { url = nil }

    public var allowsSaving: Bool { url != nil }

    /// An unreadable draft should still be available to forget.
    public var hasFile: Bool {
        guard let url else { return false }
        var isDirectory: ObjCBool = false
        return FileManager.default.fileExists(atPath: url.path, isDirectory: &isDirectory) && !isDirectory.boolValue
    }

    public func save(_ draft: PricingDraft) throws {
        guard let url else { throw CocoaError(.fileWriteNoPermission) }
        try FileManager.default.createDirectory(at: url.deletingLastPathComponent(),
                                                withIntermediateDirectories: true)
        try JSONEncoder().encode(draft).write(to: url, options: .atomic)
    }

    public func load() throws -> PricingDraft? {
        guard let url else { return nil }
        do {
            return try JSONDecoder().decode(PricingDraft.self, from: Data(contentsOf: url))
        } catch let error as CocoaError where error.code == .fileReadNoSuchFile {
            return nil
        }
    }

    public func forget() throws {
        // Unlike recursive removal, unlink refuses a directory at the draft path.
        guard let url, unlink(url.path) != 0 else { return }
        let code = errno
        if code != ENOENT { throw POSIXError(POSIXErrorCode(rawValue: code) ?? .EIO) }
    }
}
