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

    /// Mail's list has no Message-ID for the message.
    func forgetMessageID(row: Int64) throws {
        try execute("""
            UPDATE message_global_data SET message_id_header = NULL
                WHERE ROWID = (SELECT global_message_id FROM messages WHERE ROWID = \(row));
            """)
    }

    /// Mail lists the message but has not downloaded it.
    func removeText(row: Int64) throws {
        let files = FileManager.default.enumerator(at: version, includingPropertiesForKeys: nil)
        for case let url as URL in files ?? .init() where url.lastPathComponent == "\(row).emlx" {
            try FileManager.default.removeItem(at: url)
        }
    }

    /// One more message in the first account's inbox (or `mailbox`).
    func add(row: Int64, name: String, address: String, subject: String, summary: String = "", date: Date,
             mailbox: String = "imap://\(account)/INBOX", read: Bool = false, raw: String) throws {
        let quote = { (text: String) in "'" + text.replacingOccurrences(of: "'", with: "''") + "'" }
        let id = row + 500_000
        try execute("""
            INSERT INTO mailboxes (url) SELECT \(quote(mailbox)) WHERE NOT EXISTS
                (SELECT 1 FROM mailboxes WHERE url = \(quote(mailbox)));
            INSERT INTO subjects VALUES (\(id), \(quote(subject)));
            INSERT INTO addresses VALUES (\(id), \(quote(address)), \(quote(name)));
            INSERT INTO summaries VALUES (\(id), \(quote(summary)));
            INSERT INTO message_global_data VALUES (\(id), \(quote("<added-\(row)@example.com>")));
            INSERT INTO messages SELECT \(row), \(id), \(id), '', \(id), \(Int(date.timeIntervalSince1970)), ROWID,
                \(read ? 1 : 0), 0, \(id), 0 FROM mailboxes WHERE url = \(quote(mailbox));
            """)
        let ref = MailboxRef(url: mailbox)
        var directory = version.appending(path: ref.accountID)
        for component in ref.path { directory.append(path: "\(component).mbox") }
        directory.append(path: "9E3B6A40-1111-4000-8000-000000000001/Data\(AppleMailSource.shardPath(for: row))/Messages")
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
        let text = Data("Message-ID: <added-\(row)@example.com>\n\(raw)".utf8)
        try (Data("\(text.count)\n".utf8) + text).write(to: directory.appending(path: "\(row).emlx"))
    }
}
