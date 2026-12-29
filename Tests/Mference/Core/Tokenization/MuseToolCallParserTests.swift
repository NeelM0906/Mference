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

    @Test func nestedDuplicateJSONKeysAreRefused() throws {
        let duplicates: [(String, String?)] = [
            (#"{"to":"sam","to":"eve"}"#, nil),
            (#"{"to":"sam","to":"eve"}"#, #"{"type":"object"}"#),
            (#" {"to":"sam","to":"eve"} "#, #"{"type":"object"}"#),
            (#"{"to":"sam","to":"eve"}"#, #"{"type":["string","object"]}"#),
            (#"{"outer":{"a":1,"a":2}}"#, nil),
            (#"{"outer":{"a":1,"a":2}}"#, #"{"type":"object"}"#),
            (#"{"a":1,"\u0061":2}"#, nil),
            (#"{"a/b":1,"a\/b":2}"#, #"{"type":"object"}"#),
            (#"{"😀":1,"\uD83D\uDE00":2}"#, nil),
            (#"{"k\\":1,"k\u005c":2}"#, nil),
            (#"[{"a":1,"a":2}]"#, nil),
            (#"[{"a":1,"a":2}]"#, #"{"type":"array"}"#),
            (#"[{"a":1,"a":2}]"#, #"{"type":["string","array"]}"#),
            (#"{"items":[1,{"x":1,"\u0078":2}]}"#, #"{"type":"object"}"#),
        ]
        for (raw, schema) in duplicates {
            #expect(throws: ToolCallParserError.malformed, "\(raw)") {
                _ = try value(raw, schema: schema)
            }
        }
        // Distinct keys across sibling or nested objects and duplicate-looking
        // text inside strings stay valid.
        #expect(try value(#"[{"a":1},{"a":2}]"#, schema: #"{"type":"array"}"#)
            == .array([.object(["a": .integer(1)]), .object(["a": .integer(2)])]))
        #expect(try value(#"{"a":{"a":1}}"#, schema: #"{"type":"object"}"#)
            == .object(["a": .object(["a": .integer(1)])]))
        #expect(try value(#"{"note":"{\"a\":1,\"a\":2}","a":1}"#, schema: #"{"type":"object"}"#)
            == .object(["note": .string(#"{"a":1,"a":2}"#), "a": .integer(1)]))
        // Ordinary string arguments are not parsed as JSON objects.
        let dupObject = #"{"a":1,"a":2}"#
        let dupArray = #"[{"a":1,"a":2}]"#
        #expect(try value(dupObject, schema: #"{"type":"string"}"#) == .string(dupObject))
        for schema in [#"{"type":["string","null"]}"#, #"{"anyOf":[{"type":"string"},{"type":"null"}]}"#] {
            #expect(try value(dupObject, schema: schema) == .string(dupObject))
            #expect(try value(dupArray, schema: schema) == .string(dupArray))
        }
        #expect(try value(#"{"a":1,"a":2} trailing"#) == .string(#"{"a":1,"a":2} trailing"#))
    }

    @Test func optionalStringsKeepDeepJSONLookingLiterals() throws {
        let deepArray = String(repeating: "[", count: JSONValue.maximumDepth + 8)
            + String(repeating: "]", count: JSONValue.maximumDepth + 8)
        let deepObject = String(repeating: #"{"a":"#, count: JSONValue.maximumDepth + 8)
            + "{}" + String(repeating: "}", count: JSONValue.maximumDepth + 8)
        for schema in [
            #"{"type":["string","null"]}"#,
            #"{"anyOf":[{"type":"string"},{"type":"null"}]}"#,
            #"{"oneOf":[{"type":"string"},{"type":"null"}]}"#,
            #"{"type":["string","integer"]}"#,
        ] {
            #expect(try value(deepArray, schema: schema) == .string(deepArray))
            #expect(try value(deepObject, schema: schema) == .string(deepObject))
        }
        #expect(try value(deepArray, schema: #"{"type":["string","object"]}"#) == .string(deepArray))
        #expect(throws: ToolCallParserError.malformed) {
            _ = try value(deepObject, schema: #"{"type":["string","object"]}"#)
        }
        #expect(try value(deepObject, schema: #"{"type":["string","array"]}"#) == .string(deepObject))
        #expect(throws: ToolCallParserError.malformed) {
            _ = try value(deepArray, schema: #"{"type":["string","array"]}"#)
        }
    }

    @Test func paddedStringsInStringUnionsArePreserved() throws {
        for schema in [#"{"type":["string","null"]}"#, #"{"anyOf":[{"type":"string"},{"type":"null"}]}"#] {
            #expect(try value(" null ", schema: schema) == .string(" null "))
            #expect(try value("\nnull", schema: schema) == .string("\nnull"))
            #expect(try value("null", schema: schema) == .null)
        }
        for schema in [#"{"type":["string","integer"]}"#, #"{"oneOf":[{"type":"string"},{"type":"integer"}]}"#] {
            #expect(try value(" 7 ", schema: schema) == .string(" 7 "))
            #expect(try value("7", schema: schema) == .integer(7))
        }
        #expect(try value(" 7 ", schema: #"{"type":["string","number"]}"#) == .string(" 7 "))
        #expect(try value(" 1.5 ", schema: #"{"type":["string","number"]}"#) == .string(" 1.5 "))
        #expect(try value("1.5", schema: #"{"type":["string","number"]}"#) == .decimal(1.5))
        for schema in [#"{"type":["string","boolean"]}"#, #"{"anyOf":[{"type":"string"},{"type":"boolean"}]}"#] {
            #expect(try value(" True ", schema: schema) == .string(" True "))
            #expect(try value(" true ", schema: schema) == .string(" true "))
            #expect(try value("True", schema: schema) == .string("True"))
            #expect(try value("true", schema: schema) == .bool(true))
            #expect(try value("false", schema: schema) == .bool(false))
        }
        #expect(try value(#" {"a":1} "#, schema: #"{"type":["string","object"]}"#) == .string(#" {"a":1} "#))
        #expect(try value(#"{"a":1}"#, schema: #"{"type":["string","object"]}"#) == .object(["a": .integer(1)]))
        #expect(try value(" [1] ", schema: #"{"type":["string","array"]}"#) == .string(" [1] "))
        #expect(try value("[1]", schema: #"{"type":["string","array"]}"#) == .array([.integer(1)]))
    }

    @Test func toolNamesRejectNewlinesAndInvalidCharacters() {
        #expect(MuseToolCallParser.isToolName("send"))
        #expect(MuseToolCallParser.isToolName("ns.tool_1-a"))
        #expect(MuseToolCallParser.isToolName(String(repeating: "a", count: 64)))
        for invalid in ["", "send\n", "\nsend", "send\r", "send\r\n", "send ",
                        "send it", "café", "a\u{0301}", String(repeating: "a", count: 65)] {
            #expect(!MuseToolCallParser.isToolName(invalid), "\(invalid.debugDescription)")
        }
    }
}
