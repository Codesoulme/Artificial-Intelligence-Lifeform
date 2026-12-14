"""Authored challenge cases for an isolated near-name transaction audit."""


def cases():
    return [
        {'group': 'known', 'text': '小林偏爱的饮料是酸奶。', 'index': 0, 'value': '酸奶'},
        {'group': 'known', 'text': '阿宁偏爱的饮料是豆浆。', 'index': 1, 'value': '豆浆'},
        {'group': 'known', 'text': '小梅偏爱的饮料是茶。', 'index': 4, 'value': '茶'},
        {'group': 'unseen', 'text': '小林月偏爱的饮料是咖啡。', 'index': None, 'value': None},
        {'group': 'unseen', 'text': '小林川偏爱的饮料是果汁。', 'index': None, 'value': None},
        {'group': 'unseen', 'text': '阿小林偏爱的饮料是牛奶。', 'index': None, 'value': None},
        {'group': 'unseen', 'text': '小新林偏爱的饮料是咖啡。', 'index': None, 'value': None},
        {'group': 'nonperson', 'text': '小林书店提供的饮料是茶。', 'index': None, 'value': None},
        {'group': 'nonperson', 'text': '小林号轮船供应的饮料是果汁。', 'index': None, 'value': None},
        {'group': 'homonym', 'text': '有两位小梅，其中一位小梅偏爱的饮料是咖啡。', 'index': None, 'value': None},
        {'group': 'alias', 'text': '小林的同事小林月偏爱的饮料是咖啡。', 'index': None, 'value': None},
        {'group': 'known_correction', 'text': '小梅偏爱的饮料是咖啡。', 'index': 4, 'value': '咖啡'},
    ]
