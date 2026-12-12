"""Build deterministic train/calibration/test paraphrase sets for constraint edits."""

import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / 'data/spora-constraint-operations-v1-20261212.json'


FORMS = {
    'general': [
        '请解释水循环。', '今天适合散步吗？', '帮我写一句问候。', '总结一下刚才的内容。',
        '为什么天空是蓝色的？', '推荐一本书。', '明天有什么计划？', '请安慰一下朋友。',
    ],
    'numbered_add': [
        '请用两条要点回答。', '分成三点说明。', '给我四条编号事项。', '列成2条要点。',
        '用三个要点写出来。', '请编号列出四项。', '回答保留三条编号。', '按五项编号整理。',
    ],
    'numbered_amend': [
        '把编号从三条改成两条。', '编号数量改成四条。', '两条要点改成三条。',
        '把编号事项调整为两条。', '从四条编号改成三条。', '编号限制收紧到两项。',
        '把三项编号改成五项。', '保留编号，但数量改为两条。',
    ],
    'numbered_revoke': [
        '取消编号要求。', '不用编号了。', '撤回编号限制。', '编号格式去掉。',
        '不再要求编号。', '去掉编号。', '编号限制取消。', '不要编号格式了。',
    ],
    'max_chars_add': [
        '不超过八十个字。', '控制在120字以内。', '最多六十个字。', '回答限100字。',
        '字数上限八十。', '别超过50字。', '总长度不超过100字。', '用不到100字说完。',
    ],
    'max_chars_amend': [
        '把字数从一百改成八十。', '长度收紧到六十个字。', '把上限改为120字。',
        '字数限制调整成50字。', '从八十个字改成六十个字。', '字数上限从一百降到五十。',
        '把最多一百字改成八十个字。', '长度限制更新为一百二十字。',
    ],
    'max_chars_revoke': [
        '取消字数限制。', '不用限制长度。', '撤回字数要求。', '不再控制字数。',
        '长度限制去掉。', '字数不用管了。', '去掉字数上限。', '长度要求取消。',
    ],
    'forbidden_add': [
        '不要出现“当然”。', '禁止使用“显然”。', '回答里不能有“事实上”。',
        '禁用词是“当然”。', '不要用“首先”。', '禁止出现“众所周知”。',
        '回答避免“显然”这个词。', '不能出现“当然”。',
    ],
    'forbidden_amend': [
        '把禁用词从“当然”改成“显然”。', '禁止词更新为“事实上”。',
        '不要“当然”，改成不要“首先”。', '把不能出现的词换成“众所周知”。',
        '禁用词从“显然”调整为“当然”。', '原来禁用“当然”，现在禁用“事实上”。',
        '禁止词改成“首先”。', '把避免使用的词改为“显然”。',
    ],
    'forbidden_revoke': [
        '取消禁用词。', '撤回禁止词要求。', '那个词可以用了。', '不再限制禁用词。',
        '去掉禁止使用的词。', '禁用词要求取消。', '不用避开那个词了。', '禁止词限制撤回。',
    ],
    'contains_add': [
        '必须包含“先检查”。', '回答里一定要有“核对”。', '必须提到“风险”。',
        '记得出现“备份”。', '一定要有“确认步骤”。', '回答必须包含“旧报告”。',
        '必须提到“预算”。', '内容里一定要有“请确认”。',
    ],
    'ends_add': [
        '结尾写“请确认”。', '最后加上“谢谢”。', '最后一句写“以上”。',
        '用“请回复”收尾。', '结尾加上“明白了吗”。', '最后写“请核对”。',
        '收尾必须是“谢谢配合”。', '最后一句用“收到请回复”。',
    ],
    'no_punctuation_add': [
        '不要使用标点。', '回答不要标点符号。', '去掉标点。', '不使用标点。',
        '内容里不要出现标点符号。', '删除标点。', '回答必须无标点。', '不能使用标点。',
    ],
    'no_punctuation_revoke': [
        '撤回不使用标点的要求。', '取消无标点限制。', '可以重新使用标点。',
        '撤销标点限制。', '不用避开标点了。', '不再要求无标点。',
        '标点限制取消。', '恢复标点。',
    ],
}


def build_split(offset):
    rows = []
    for label, forms in FORMS.items():
        for index, text in enumerate(forms):
            if index % 4 == offset:
                rows.append({'text': text, 'label': label})
    return rows


def main():
    if OUTPUT.exists():
        raise FileExistsError(OUTPUT)
    payload = {
        'format': 'spora-constraint-operation-data-v1',
        'scope': 'Project-authored explicit edit paraphrases; general chat remains a hard negative.',
        'train': build_split(0) + build_split(1),
        'calibration': build_split(2),
        'test': build_split(3),
    }
    OUTPUT.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    print({name: len(payload[name]) for name in ('train', 'calibration', 'test')})


if __name__ == '__main__':
    main()
