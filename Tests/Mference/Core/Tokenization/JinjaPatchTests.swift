import Jinja
import Testing

/// The local swift-jinja patches (`Vendor/swift-jinja`): literal braces keep
/// their whitespace-control behaviour, the `nullOutput` policy renders `none`
/// as Python does while leaving null tests and omitted `else` alone, `tojson`
/// takes `separators` and `sort_keys`, and block keywords are plain names
/// outside statement position.
@Suite("Jinja local patches: null output and literal-brace whitespace")
struct JinjaPatchTests {
    @Test func pythonNullOutputIsScopedAndPreservesNullTests() throws {
        let template = try Template("{% macro value(x) %}{{ x }}{% endmacro %}{{ value(none) }}|{{ missing }}|{{ none is none }}")
        let environment = Environment()
        environment.policies.nullOutput = "None"
        #expect(try template.render([:], environment: environment) == "None||true")
        #expect(try template.render([:]) == "||true")
        let conditional = try Template("{{ 'x' if false }}|{{ 'x' if false else none }}|{{ ('x' if false) is undefined }}")
        #expect(try conditional.render([:], environment: environment) == "|None|true")
        #expect(try conditional.render([:]) == "||true")
    }

    @Test func literalBracesDoNotAcquireProtectiveSpaces() throws {
        let source = "parameters:{\n{%- if true -%}properties:{ {{- 'value' -}} }{%- endif -%}"
        #expect(try Template(source).render([:]) == "parameters:{properties:{value}")
        #expect(try Template("a{ \n{#- note -#}\n b").render([:]) == "a{b")
    }

    @Test func tojsonTakesSeparatorsAndSortKeys() throws {
        // transformers' tojson passes both through to json.dumps.
        let v = #"{%- set v = {"b": 1, "a": [1, "é"]} -%}"#
        func render(_ expression: String) throws -> String {
            try Template(v + "{{ v | " + expression + " }}").render([:])
        }
        #expect(try render(#"tojson(sort_keys=true, separators=(",", ":"))"#) == #"{"a":[1,"é"],"b":1}"#)
        #expect(try render(#"tojson(separators=(",", ":"))"#) == #"{"b":1,"a":[1,"é"]}"#)
        #expect(try render("tojson(sort_keys=true)") == #"{"a": [1, "é"], "b": 1}"#)
        // Without the new arguments nothing changes.
        #expect(try render("tojson") == #"{"b": 1, "a": [1, "é"]}"#)
        #expect(throws: (any Error).self) { try render(#"tojson(separators=(",",))"#) }
    }

    @Test func quotedDelimitersAreData() throws {
        #expect(try Template("{{ 'a -}} b' }}").render([:]) == "a -}} b")
        #expect(try Template("{{ 'a {%- b' }}").render([:]) == "a {%- b")
    }

    @Test func blockKeywordsAreNamesOutsideStatementPosition() throws {
        // Jinja reserves `call`, `filter`, `macro` and the other block words
        // only where a statement starts; Qwen4's chat template loops
        // `for call in message.get('tool_calls')`.
        let context: [String: Value] = [
            "calls": [["id": "a"], ["id": "b"]],
            "filter": "f", "macro": "m", "generation": "g",
        ]
        let loop = #"{%- for call in calls -%}{%- if call is mapping -%}{{ call.id }}{%- endif -%}{%- endfor -%}"#
        #expect(try Template(loop).render(context) == "ab")
        let set = #"{%- set call = calls[1] -%}{{ call['id'] }}|{{ [call.id, filter, macro, generation] | join(',') }}"#
        #expect(try Template(set).render(context) == "b|b,f,m,g")
        let names = #"{%- for endcall, endfilter in [[1, 2]] -%}{{ endcall + endfilter }}{%- endfor -%}"#
        #expect(try Template(names).render(context) == "3")
        // The statements themselves still parse as blocks.
        let block = #"{%- macro m() -%}<{{ caller() }}>{%- endmacro -%}{%- call m() -%}x{%- endcall -%}"#
            + #"{%- filter upper -%}y{%- endfilter -%}"#
        #expect(try Template(block).render(context) == "<x>Y")
    }

    @Test func arrayMembershipPreservesNumericEquivalenceAcrossTypes() throws {
        let tmpl = try Template("{{ 3 in [3.0] }}|{{ 3.0 in [3] }}|{{ '3' in [3] }}|{{ 1 in ['1', '2'] }}|{{ [3, '3'] | select('in', [3.0]) | list }}")
        #expect(try tmpl.render([:]) == "true|true|false|false|[3]")
    }
}
