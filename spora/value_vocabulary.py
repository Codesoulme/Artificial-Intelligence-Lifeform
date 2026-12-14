"""Canonical surface words for the native finite value-memory indices."""


VALUE_WORDS = (
    '茶',
    '咖啡',
    '牛奶',
    '果汁',
    '豆浆',
    '可乐',
    '水',
    '酸奶',
)


def value_word(index):
    if type(index) is not int or not 0 <= index < len(VALUE_WORDS):
        raise ValueError('Value index is outside the named vocabulary')
    return VALUE_WORDS[index]
