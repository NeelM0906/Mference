import Foundation

/// A message's header fields by lowercased name, repeated ones too
/// (`MIMEPart` keeps the first of each).
struct MailHeaders: Sendable, Hashable {
    private var fields: [String: [String]] = [:]

    init(_ fields: [String: String]) { self.fields = fields.mapValues { [$0] } }

    init(text: String) {
        var name: String?
        // "\r\n" is one character. A lone "\r" ends no line, or a sender's words
        // that a server repeats could start a field.
        for line in text.split(omittingEmptySubsequences: false, whereSeparator: { $0 == "\n" || $0 == "\r\n" }) {
            if line.allSatisfy({ $0 == "\r" }) { break }
            if let first = line.first, first == " " || first == "\t" {
                // More of the field above.
                guard let name, let last = fields[name]?.indices.last else { continue }
                fields[name, default: []][last] += " " + line.trimmingCharacters(in: .whitespacesAndNewlines)
            } else if let colon = line.firstIndex(of: ":") {
                // Odd characters in a name do not hide the field.
                let new = String(decoding: line[..<colon].utf8.filter { (0x21...0x7E).contains($0) }, as: UTF8.self).lowercased()
                fields[new, default: []].append(
                    line[line.index(after: colon)...].trimmingCharacters(in: .whitespacesAndNewlines))
                name = new
            } else {
                name = nil
            }
        }
    }

    var isEmpty: Bool { fields.isEmpty }
    /// The first field of that name.
    subscript(name: String) -> String? { fields[name]?.first }
    /// Every field of that name, from the top of the message.
    func all(_ name: String) -> [String] { fields[name] ?? [] }
}

extension AppleMailSource {
    /// Mail headers read at once; a message with more is read a second time.
    static let headerBytes = 64 * 1024
    static let maximumHeaderBytes = 512 * 1024

    /// The message's header fields, without reading its text; nil when Mail
    /// has no file for it in the usual place.
    func headers(of message: MailMessageSummary) throws -> MailHeaders? {
        guard let url = emlxURL(for: message, searching: false) else { return nil }
        let handle = try FileHandle(forReadingFrom: url)
        defer { try? handle.close() }
        var data = try handle.read(upToCount: Self.headerBytes) ?? Data()
        if MIMEPart.headerEnd(in: data) == nil, data.count == Self.headerBytes {
            data.append(try handle.read(upToCount: Self.maximumHeaderBytes - Self.headerBytes) ?? Data())
        }
        // The line with the byte count comes first (`MailMessageParser.parseEMLX`).
        if let newline = data.prefix(21).firstIndex(of: 0x0A),
           data[..<newline].allSatisfy({ (0x30...0x39).contains($0) || $0 == 0x20 }) {
            data = Data(data[data.index(after: newline)...])
        }
        let end = MIMEPart.headerEnd(in: data)?.lowerBound ?? data.endIndex
        let headers = MailHeaders(text: String(decoding: data[..<end], as: UTF8.self))
        return headers.isEmpty ? nil : headers
    }
}
