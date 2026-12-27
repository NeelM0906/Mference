import Mference
@testable import MferenceEngine
@testable import MferenceServerCore

/// A small ChatML template with the tool blocks of the Qwen templates, so a
/// validated request can be rendered without a model.
enum ChatMLTemplateFixture {
    static let source = """
    {%- if tools %}<|im_start|>system
    <tools>{% for tool in tools %}
    {{ tool | tojson }}{% endfor %}
    </tools><|im_end|>
    {% endif %}
    {%- for message in messages %}<|im_start|>{{ message.role }}
    {% if message.role == 'tool' %}<tool_response>
    {{ message.content }}
    </tool_response>{% else %}{{ message.content }}{% endif %}
    {%- for call in message.tool_calls or [] %}<tool_call>
    <function={{ call.function.name }}>
    {%- for name, value in call.function.arguments | items %}
    <parameter={{ name }}>{{ value | tojson }}</parameter>
    {%- endfor %}
    </function>
    </tool_call>{% endfor %}<|im_end|>
    {% endfor %}
    """

    static func render(_ request: ValidatedChatRequest) throws -> String {
        try LlamaChatTemplate(source: source, bosToken: nil, eosToken: nil)
            .render(messages: request.messages, tools: request.tools, keywordArguments: [:])
    }
}
