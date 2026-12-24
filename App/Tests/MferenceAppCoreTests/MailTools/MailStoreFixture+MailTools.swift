import Foundation
@testable import MferenceAppCore
import SQLite3

/// Changes to the made-up store that the mail tools' tests need.
extension MailStoreFixture {
    private var version: URL { root.appending(path: "V10") }

    private func execute(_ sql: String) throws {
        var db: OpaquePointer?
        defer { sqlite3_close(db) }
        guard sqlite3_open(version.appending(path: "MailData/Envelope Index").path, &db) == SQLITE_OK,
              sqlite3_exec(db, sql, nil, nil, nil) == SQLITE_OK else {
            throw MailSourceError.unreadable(db.map { String(cString: sqlite3_errmsg($0)) } ?? "open")
        }
    }

    /// Labels a stored message into one more mailbox, as Gmail does.
    func label(row: Int64, into mailbox: String) throws {
        try execute("""
            INSERT INTO mailboxes (url) VALUES ('\(mailbox)');
            INSERT INTO labels VALUES (\(row), last_insert_rowid());
            """)
    }

    /// Mail lists the message but has not downloaded it.
    func removeText(row: Int64) throws {
        let files = FileManager.default.enumerator(at: version, includingPropertiesForKeys: nil)
        for case let url as URL in files ?? .init() where url.lastPathComponent == "\(row).emlx" {
            try FileManager.default.removeItem(at: url)
        }
    }
}
