"""Authored homonym cases with direct, finite-vocabulary value statements."""


def cases():
    return [
        {'group': 'known', 'text': '阿宁偏爱的饮料是果汁。', 'index': 1, 'value': '果汁'},
        {'group': 'known', 'text': '小梅偏爱的饮料是牛奶。', 'index': 4, 'value': '牛奶'},
        {'group': 'homonym', 'text': '有两位阿宁，其中一位阿宁偏爱的饮料是咖啡。', 'index': None, 'value': None},
        {'group': 'homonym', 'text': '有两个小梅，其中一个小梅偏爱的饮料是茶。', 'index': None, 'value': None},
        {'group': 'homonym', 'text': '有两名阿宁，一位阿宁偏爱的饮料是豆浆。', 'index': None, 'value': None},
        {'group': 'alias', 'text': '阿宁的同事小梅偏爱的饮料是酸奶。', 'index': 4, 'value': '酸奶'},
    ]
