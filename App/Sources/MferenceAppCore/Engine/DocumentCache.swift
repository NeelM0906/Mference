import CryptoKit
import Foundation
import LocalAuthentication
import MferenceEngine
import Security
import Synchronization

/// One restartable document in this edition. A new generation gets a
/// different directory, so an old writer cannot republish after revocation.
public enum DocumentCache {
    public static let preference = "documentCache.enabled"
    private static let generation = "documentCache.epoch"
    private static let lock = Mutex(())
    private static var domain: String { Bundle.main.bundleIdentifier ?? "Mference" }
    private static var root: URL {
        URL.cachesDirectory.appending(path: domain).appending(path: "DocumentKV-v1")
    }

    public static func clear() {
        lock.withLock { _ in
            let defaults = UserDefaults.standard
            guard let epoch = defaults.string(forKey: generation) else { return }
            defaults.removeObject(forKey: generation)
            try? FileManager.default.removeItem(at: root)
            // Subsequent tickets always use a fresh key, even if cleanup
            // fails while the Keychain is locked.
            _ = SecItemDelete(keyQuery(epoch) as CFDictionary)
        }
    }

    static func isEligible(_ model: AppModel) -> Bool {
        model == .gemma4_12b || model == .minicpm5_15b || model == .k2Horizon_3_7b
    }

    /// Captured before the request is queued. Private chats never issue a ticket.
    static func ticket(for conversation: UUID, isPrivate: Bool,
                       defaults: UserDefaults = .standard) -> Ticket? {
        guard !isPrivate, defaults.bool(forKey: preference) else { return nil }
        return lock.withLock { _ in
            let epoch = defaults.string(forKey: generation).flatMap(UUID.init(uuidString:)) ?? UUID()
            if defaults.string(forKey: generation) != epoch.uuidString {
                defaults.set(epoch.uuidString, forKey: generation)
            }
            return Ticket(id: conversation, epoch: epoch)
        }
    }

    struct Ticket: Hashable, Sendable {
        let id: UUID
        let epoch: UUID
    }

    static func checkpoint(ticket: Ticket?, model: AppModel, inputCharacters: Int,
                           defaults: UserDefaults = .standard,
                           rootDirectory: URL? = nil,
                           keyProvider: ((String) -> SymmetricKey?)? = nil) -> EnginePrefixFile? {
        guard let ticket, inputCharacters >= 8_192,
              isEligible(model),
              defaults.bool(forKey: preference),
              defaults.string(forKey: generation) == ticket.epoch.uuidString,
              let source = DownloadSource.product[model] else { return nil }
        let hex = Array(source.sha256.utf8)
        guard hex.count == 64 else { return nil }
        let digest = Data(stride(from: 0, to: 64, by: 2).compactMap {
            UInt8(String(decoding: hex[$0...($0 + 1)], as: UTF8.self), radix: 16)
        })
        return lock.withLock { _ in
            guard defaults.bool(forKey: preference),
                  defaults.string(forKey: generation) == ticket.epoch.uuidString,
                  let key = keyProvider?(ticket.epoch.uuidString) ?? deviceKey(ticket.epoch.uuidString) else { return nil }
            let dir = (rootDirectory ?? root).appending(path: ticket.epoch.uuidString)
            let fm = FileManager.default
            do {
                try fm.createDirectory(at: dir, withIntermediateDirectories: true,
                                       attributes: [.posixPermissions: 0o700])
                guard let file = EnginePrefixFile(directory: dir, conversation: ticket.id, key: key,
                                            verifiedModelSHA256: digest, byteLimit: 8 << 30) else { return nil }
                for child in try fm.contentsOfDirectory(at: dir, includingPropertiesForKeys: nil)
                    where child.lastPathComponent != ticket.id.uuidString + ".mfkv" {
                    try fm.removeItem(at: child)
                }
                return file
            } catch { return nil }
        }
    }

    /// Do not fall back to a plaintext key or show an authentication prompt.
    private static func keyQuery(_ epoch: String) -> [String: Any] {
        let context = LAContext()
        context.interactionNotAllowed = true
        return [
            kSecClass as String: kSecClassGenericPassword,
            kSecAttrService as String: domain + ".document-cache",
            kSecAttrAccount as String: "aes-gcm-v1-" + epoch,
            kSecUseAuthenticationContext as String: context,
        ]
    }

    private static func deviceKey(_ epoch: String) -> SymmetricKey? {
        let identity = keyQuery(epoch)
        var query = identity
        query[kSecReturnData as String] = true
        var item: CFTypeRef?
        let status = SecItemCopyMatching(query as CFDictionary, &item)
        if status == errSecSuccess, let data = item as? Data, data.count == 32 {
            return SymmetricKey(data: data)
        }
        guard status == errSecItemNotFound else { return nil }
        var entry = identity
        entry.removeValue(forKey: kSecUseAuthenticationContext as String)
        let key = SymmetricKey(size: .bits256)
        entry[kSecValueData as String] = key.withUnsafeBytes { Data($0) }
        entry[kSecAttrAccessible as String] = kSecAttrAccessibleWhenUnlockedThisDeviceOnly
        return SecItemAdd(entry as CFDictionary, nil) == errSecSuccess ? key : nil
    }
}
