import Foundation
import Testing
@testable import Mference

/// The ATEM body of a Muse Glimmer tool message.
@Suite("Muse tool call parser")
struct MuseToolCallParserTests {
    private func parse(_ body: String, schemas: [String: JSONValue] = [:]) throws -> ParsedToolCall {
        try MuseToolCallParser().parse(body, allowedTools: ["send"], id: "call_1", toolSchemas: schemas)
    }

    /// One call to `send`, with each parameter as the template writes it.
    private func call(_ parameters: [(String, String)], name: String = "send") -> String {
        "<atem:function_calls>\n<atem:invoke name=\"\(name)\">\n"
            + parameters.map { "<atem:parameter name=\"\($0.0)\">\($0.1)</atem:parameter>\n" }.joined()
            + "</atem:invoke>\n</atem:function_calls>"
    }

    /// The value `raw` becomes under `schema`, itself JSON; nil declares nothing.
    private func value(_ raw: String, schema: String? = nil) throws -> JSONValue? {
        let declared = try schema.map { try JSONDecoder().decode(JSONValue.self, from: Data($0.utf8)) }
        let tool = JSONValue.object(["properties": .object(declared.map { ["v": $0] } ?? [:])])
        return try parse(call([("v", raw)]), schemas: ["send": tool]).arguments.objectValue?["v"]
    }

    @Test func readsACall() throws {
        let parsed = try parse(call([("to", "sam"), ("copies", "2")]))
        #expect(parsed == ParsedToolCall(id: "call_1", name: "send",
                                         arguments: .object(["to": .string("sam"), "copies": .integer(2)]),
                                         argumentsJSON: #"{"copies":2,"to":"sam"}"#))
        #expect(try parse(call([])).arguments == .object([:]))
        // Whitespace between tags is layout.
        #expect(try parse("\n " + call([]).replacingOccurrences(of: "\n", with: "") + "\n").name == "send")
    }

    @Test func aDeclaredTypeDecides() throws {
        for text in ["123", "true", "null", "[1]", "1.50"] {
            #expect(try value(text, schema: #"{"type":"string"}"#) == .string(text))
        }
        #expect(try value("5", schema: #"{"type":"integer"}"#) == .integer(5))
        #expect(try value("1.5", schema: #"{"type":"number"}"#) == .decimal(1.5))
        #expect(try value("True", schema: #"{"type":"boolean"}"#) == .bool(true))
        #expect(try value(#"[1, "a"]"#, schema: #"{"type":"array"}"#) == .array([.integer(1), .string("a")]))
        #expect(try value(#"{"a": null}"#, schema: #"{"type":"object"}"#) == .object(["a": .null]))
        // What a value fails to be is left for the tool's own check.
        #expect(try value("five", schema: #"{"type":"integer"}"#) == .string("five"))
        // Nothing declared: the text's own JSON type.
        #expect(try value("5") == .integer(5))
        #expect(try value("five") == .string("five"))
    }

    /// Optional strings are the common case: `{"anyOf": [string, null]}`.
    @Test func aStringAmongOtherTypesStaysText() throws {
        for schema in [#"{"type":["string","null"]}"#, #"{"anyOf":[{"type":"string"},{"type":"null"}]}"#] {
            #expect(try value("5551234", schema: schema) == .string("5551234"))
            #expect(try value("true", schema: schema) == .string("true"))
            #expect(try value("null", schema: schema) == .null)
        }
        #expect(try value("7", schema: #"{"type":["string","integer"]}"#) == .integer(7))
        #expect(try value("007", schema: #"{"oneOf":[{"type":"string"},{"type":"integer"}]}"#) == .string("007"))
        #expect(try value("7", schema: #"{"type":["string","number"]}"#) == .integer(7))
    }

    /// The template writes values as they are, so nothing in one is undone.
    @Test func valuesAreLiteral() throws {
        for text in ["", "  padded \n", "a &amp; <b>\"c\"</b>", "f <| x |> y",
                     "</atem:invoke> </atem:function_calls>"] {
            #expect(try value(text, schema: #"{"type":"string"}"#) == .string(text))
        }
    }

    /// U+0600 joins what follows it and U+0301 what precedes it, so beside a
    /// tag either makes one `Character` with it.
    @Test func joiningMarksDoNotHideATag() throws {
        let text = "\u{0301}x\u{0600}"
        let parsed = try parse(call([("to", text), ("copies", "2")]))
        let arguments = try #require(parsed.arguments.objectValue)
        guard case .string(let to)? = arguments["to"] else {
            Issue.record("expected a string, got \(arguments)")
            return
        }
        #expect(Array(to.utf8) == Array(text.utf8))
        #expect(arguments["copies"] == .integer(2))
    }

    @Test func namesAreAttributes() throws {
        let parsed = try parse(call([("who&#39;s &lt;it&gt; &quot;a&quot; &amp;amp;", "x")]))
        #expect(parsed.arguments == .object([#"who's <it> "a" &amp;"#: .string("x")]))
    }

    @Test func anUndeclaredToolIsNamed() {
        #expect(throws: ToolCallParserError.unknownTool("wipe")) { _ = try parse(call([], name: "wipe")) }
    }

    @Test func anythingButOneWholeCallIsRefused() {
        let whole = call([("to", "sam")])
        func without(_ text: String) -> String { whole.replacingOccurrences(of: text, with: "") }
        let broken: [String] = [
            "", "sam", #"{"name": "send"}"#,
            "\(whole) done", "Now: \(whole)", "\(whole)\(whole)", String(whole.dropLast()),
            without("<atem:function_calls>\n"), without("</atem:invoke>"), without("</atem:parameter>"),
            // Two calls in one block.
            "\(without("</atem:function_calls>"))\(without("<atem:function_calls>\n"))",
            whole.replacingOccurrences(of: "\"to\"", with: "\"to\" kind=\"x\""),
            call([("", "sam")]), call([("to", "sam"), ("to", "eve")]), call([], name: "send it"), call([], name: ""),
            // A value that closes its own tag: cut there, half would be sent.
            call([("to", "sam</atem:parameter> and eve")]),
        ]
        for body in broken {
            #expect(throws: ToolCallParserError.malformed, "\(body)") { _ = try parse(body) }
        }
    }

    @Test func sizeAndDepthAreBounded() {
        let deep = String(repeating: "[", count: JSONValue.maximumDepth + 8)
            + String(repeating: "]", count: JSONValue.maximumDepth + 8)
        #expect(throws: ToolCallParserError.malformed) { _ = try value(deep) }
        #expect(throws: ToolCallParserError.oversized) {
            _ = try value(String(repeating: "a", count: MuseToolCallParser.maximumBytes))
        }
    }
}
