import Darwin
import Foundation

/// A saved review carries the excerpts shown to the user. Live inputs,
/// file access and account references never enter the archive.
public struct SelectedDraft: Equatable, Codable, Sendable {
    public let sources: [SelectedSource]
    public let question: String
    public let text: String
    public let model: AppModel

    public init(sources: [SelectedSource], question: String, text: String, model: AppModel) {
        self.sources = sources
        self.question = question
        self.text = text
        self.model = model
    }
}

public struct SelectedDraftStore: Sendable {
    private let archive: LocalDraftStore<SelectedDraft>

    public static var standard: Self {
        Self(url: AppStorageLocation.applicationSupport.appending(path: "SelectedReviewDraft.json"))
    }

    public init(url: URL) { archive = LocalDraftStore(url: url) }

    public static let privateSession = Self()
    private init() { archive = LocalDraftStore(url: nil) }

    public var allowsSaving: Bool { archive.allowsSaving }
    public var hasFile: Bool { archive.hasFile }
    public func save(_ draft: SelectedDraft) throws { try archive.save(draft) }
    public func load() throws -> SelectedDraft? { try archive.load() }
    public func forget() throws { try archive.forget() }
}

/// File access shared by the scripted example and real reviews. The
/// archive is always the plain Codable snapshot, including for older saves.
struct LocalDraftStore<Draft: Codable & Sendable>: Sendable {
    private let url: URL?

    init(url: URL?) {
        guard let url, url.isFileURL, (url.host ?? "").isEmpty || url.host == "localhost" else {
            self.url = nil
            return
        }
        self.url = url
    }

    var allowsSaving: Bool { url != nil }

    /// An unreadable draft should still be available to forget.
    var hasFile: Bool {
        guard let url else { return false }
        var isDirectory: ObjCBool = false
        return FileManager.default.fileExists(atPath: url.path, isDirectory: &isDirectory) && !isDirectory.boolValue
    }

    func save(_ draft: Draft) throws {
        guard let url else { throw CocoaError(.fileWriteNoPermission) }
        try FileManager.default.createDirectory(at: url.deletingLastPathComponent(),
                                                withIntermediateDirectories: true)
        try JSONEncoder().encode(draft).write(to: url, options: .atomic)
    }

    func load() throws -> Draft? {
        guard let url else { return nil }
        do {
            return try JSONDecoder().decode(Draft.self, from: Data(contentsOf: url))
        } catch let error as CocoaError where error.code == .fileReadNoSuchFile {
            return nil
        }
    }

    func forget() throws {
        // Unlike recursive removal, unlink refuses a directory at the draft path.
        guard let url, unlink(url.path) != 0 else { return }
        let code = errno
        if code != ENOENT { throw POSIXError(POSIXErrorCode(rawValue: code) ?? .EIO) }
    }
}
