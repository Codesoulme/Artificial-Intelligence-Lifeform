"""Backbone-neutral chat-template text normalization."""


def render_chat_text(tokenizer, messages):
    text = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
    )
    if isinstance(text, (list, tuple)):
        if all(type(token) is int for token in text):
            text = tokenizer.decode(text, skip_special_tokens=False)
        elif all(isinstance(part, str) for part in text):
            text = ''.join(text)
    if not isinstance(text, str):
        raise TypeError('Chat template did not produce text')
    return text
