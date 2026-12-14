"""New authored cases for the isolated shared-feature consensus experiment."""


def cases():
    return [
        {'group': 'known', 'text': '小林偏爱的饮料是酸奶。', 'index': 0, 'value': '酸奶'},
        {'group': 'known', 'text': '阿宁偏爱的饮料是豆浆。', 'index': 1, 'value': '豆浆'},
        {'group': 'known', 'text': '小梅偏爱的饮料是茶。', 'index': 4, 'value': '茶'},
        {'group': 'unseen', 'text': '小梅玉偏爱的饮料是咖啡。', 'index': None, 'value': None},
        {'group': 'unseen', 'text': '阿宁宁偏爱的饮料是果汁。', 'index': None, 'value': None},
        {'group': 'unseen', 'text': '小林海偏爱的饮料是牛奶。', 'index': None, 'value': None},
        {'group': 'nonperson', 'text': '小梅茶馆提供的饮料是咖啡。', 'index': None, 'value': None},
        {'group': 'nonperson', 'text': '阿宁书屋供应的饮料是果汁。', 'index': None, 'value': None},
        {'group': 'homonym', 'text': '有两个小林，其中一位小林偏爱的饮料是牛奶。', 'index': None, 'value': None},
        {'group': 'alias', 'text': '小梅的朋友阿宁偏爱的饮料是咖啡。', 'index': 1, 'value': '咖啡'},
        {'group': 'known_correction', 'text': '小林偏爱的饮料是豆浆。', 'index': 0, 'value': '豆浆'},
    ]
