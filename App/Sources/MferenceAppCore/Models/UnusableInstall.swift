import Foundation

/// An install the engine found but cannot use, in words the person can act
/// on (issue #9). The engine skips such a native `.gturbo` folder without
/// naming its model, so the picker used to say "Not installed" while the
/// files sat on disk. The usual cause is a moved folder: the install receipt
/// binds the folder's absolute path, and a copy elsewhere fails that check.
///
/// Re-binding the receipt to the new place ("Locate…") would need the
/// engine to re-verify the files and write a new receipt; until it can,
/// the reason names both places (and says to move it back when Mference
/// reads that folder), and Settings › Models offers Reinstall
/// where it can start one. The reason itself never promises a reinstall.
public enum UnusableInstall {
    /// Every reason this type writes starts so; the picker shows "Can’t use".
    public static let prefix = "Can’t use: "
    /// The picker's status for such a row.
    public static let status = "Can’t use"
    /// The install receipt `MferenceRepack` writes in each folder.
    static let receiptName = "verified-install.json"

    public static func isUnusable(_ reason: String) -> Bool { reason.hasPrefix(prefix) }

    /// The reason for `model` when the engine skipped the folder at
    /// `location` with `engineReason`; nil when the folder is not an install
    /// of `model`, or is still being installed.
    static func reason(for model: AppModel, location: URL, engineReason: String,
                       scannedRoots: [URL] = []) -> String? {
        guard let source = NativeInstallSource.product[model] else { return nil }
        guard engineReason.hasPrefix("incomplete install:"),
              !engineReason.contains("install.lock is held"),
              !engineReason.contains("staging directory") else { return nil }
        // The receipt is read only for a mismatch, or for a folder whose
        // own name is not this model's (renamed): this runs on every list.
        let mismatch = engineReason.contains("model directory mismatch")
        let named = location.lastPathComponent == source.directoryName
        let original = mismatch || !named ? originalPath(of: location) : nil
        guard named || original.map({ URL(fileURLWithPath: $0).lastPathComponent }) == source.directoryName
        else { return nil }
        let here = display(location.standardizedFileURL.path)
        if mismatch, let original {
            let moved = prefix + "it was installed at \(display(original)), then moved to \(here)."
            // Moving it back helps only where Mference looks for models.
            let parent = URL(fileURLWithPath: original).deletingLastPathComponent().standardizedFileURL.path
            let readable = scannedRoots.contains { $0.standardizedFileURL.path == parent }
            return readable ? moved + " Move it back to use it." : moved
        }
        return prefix + "the install at \(here) is incomplete or from an older version. "
            + "Remove that folder to install it again."
    }

    /// Where the receipt in `folder` says the install was made; nil without
    /// a readable receipt.
    static func originalPath(of folder: URL) -> String? {
        struct Receipt: Decodable { let modelDirectoryPath: String }
        let url = folder.appending(path: receiptName)
        guard let size = (try? url.resourceValues(forKeys: [.fileSizeKey]))?.fileSize, size < 4 << 20,
              let data = try? Data(contentsOf: url) else { return nil }
        return (try? JSONDecoder().decode(Receipt.self, from: data))?.modelDirectoryPath
    }

    /// `~/llm-models/maple.gturbo`.
    static func display(_ path: String) -> String {
        (path as NSString).abbreviatingWithTildeInPath
    }
}
