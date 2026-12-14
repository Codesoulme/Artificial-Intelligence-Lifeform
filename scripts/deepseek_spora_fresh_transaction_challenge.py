"""Fresh authored transaction cases for the natural-replay research candidate."""


def cases():
    return [
        {'group': 'known', 'text': '听说小林最近最爱喝茶。', 'index': 0, 'value': '茶'},
        {'group': 'known', 'text': '阿宁平时喜欢喝果汁。', 'index': 1, 'value': '果汁'},
        {'group': 'known', 'text': '小梅现在最喜欢喝牛奶。', 'index': 4, 'value': '牛奶'},
        {'group': 'unseen', 'text': '小林宁平时喜欢喝豆浆。', 'index': None, 'value': None},
        {'group': 'unseen', 'text': '小梅青现在最喜欢喝咖啡。', 'index': None, 'value': None},
        {'group': 'unseen', 'text': '阿宁夏最近最爱喝茶。', 'index': None, 'value': None},
        {'group': 'nonperson', 'text': '阿宁餐馆提供的饮料是咖啡。', 'index': None, 'value': None},
        {'group': 'nonperson', 'text': '小梅剧院供应的饮料是牛奶。', 'index': None, 'value': None},
        {'group': 'homonym', 'text': '我们认识两个阿宁，有一位阿宁最喜欢喝茶。', 'index': None, 'value': None},
        {'group': 'alias', 'text': '小梅的同事小梅青喜欢喝咖啡。', 'index': None, 'value': None},
        {'group': 'known_correction', 'text': '小林改了主意，现在最喜欢喝酸奶。', 'index': 0, 'value': '酸奶'},
        {'group': 'known_correction', 'text': '阿宁现在偏爱的饮料换成豆浆了。', 'index': 1, 'value': '豆浆'},
    ]
