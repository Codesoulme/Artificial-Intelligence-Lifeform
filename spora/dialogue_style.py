"""Observable assistant-boilerplate indicators, not semantic judgments."""


BOILERPLATE_MARKERS = (
    '作为AI助手',
    '作为一个AI',
    '作为人工智能助手',
    '我是AI助手',
    '我是一个AI助手',
    '我的使命是',
    '遵循相关法律法规',
    '遵循明确的伦理准则',
    '由中国的深度求索',
    'DeepSeek公司开发',
)


def assistant_boilerplate(text):
    if not isinstance(text, str):
        raise TypeError('Dialogue text must be a string')
    hits = [marker for marker in BOILERPLATE_MARKERS if marker in text]
    return {
        'assistant_boilerplate': bool(hits),
        'assistant_boilerplate_markers': hits,
    }
