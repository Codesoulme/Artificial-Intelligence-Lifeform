"""Generate explicit state-to-language response lessons."""

from hashlib import sha256
import json
from pathlib import Path
import re


ROOT = Path(__file__).resolve().parents[1]
TRAIN = ROOT / 'data/spora-state-response-train-v1-20261212.json'
DEV = ROOT / 'data/spora-state-response-dev-v1-20261212.json'
MANIFEST = ROOT / 'data/spora-state-response-manifest-v1-20261212.json'
HELDOUT = ROOT / 'data/spora-state-response-heldout-v1-20261212.json'

TRAIN_NAMES = ('顾言', '林可', '苏禾', '温宁', '程野', '陆青')
DEV_NAMES = ('唐舟', '许岚', '周棠', '闻溪', '宋遥', '秦川')
TRAIN_PLACES = ('窗台', '书桌', '玄关', '书架', '厨房', '阳台')
DEV_PLACES = ('门厅', '衣帽间', '餐边柜', '工作台', '后备箱', '长椅')
TRAIN_ITEMS = ('蓝伞', '红围巾', '钥匙串', '灰手套', '文件袋', '小台灯')
DEV_ITEMS = ('绿伞', '白水壶', '门卡', '黑帽子', '资料夹', '手电筒')


def _example(category, user, answer):
    return {
        'category': category,
        'messages': [
            {'role': 'user', 'content': user},
            {'role': 'assistant', 'content': answer},
        ],
    }


def _state_prompt(state, question):
    return (
        '[STATE]\n'
        + json.dumps(state, ensure_ascii=False, sort_keys=True)
        + '\n[QUESTION]\n'
        + question
    )


def build(split):
    names = TRAIN_NAMES if split == 'train' else DEV_NAMES
    places = TRAIN_PLACES if split == 'train' else DEV_PLACES
    items = TRAIN_ITEMS if split == 'train' else DEV_ITEMS
    examples = []
    for index in range(24):
        item = items[index % len(items)]
        first = places[index % len(places)]
        current = places[(index + 2) % len(places)]
        state = {
            'locations': {item: current},
            'location_history': {item: [first, current]},
            'location_focus': item,
        }
        question = (
            f'{item}现在在哪里？'
            if split == 'train'
            else f'目前{item}在什么地方？'
        )
        examples.append(_example(
            'item',
            _state_prompt(state, question),
            f'{current}。',
        ))
        fallback = (
            '如果那里没有，最早回哪里找？'
            if split == 'train'
            else '要是也没找到，最开始应该去哪里找？'
        )
        examples.append(_example(
            'item',
            _state_prompt(state, fallback),
            f'{first}。',
        ))
    for index in range(36):
        first = names[index % len(names)]
        second = names[(index + 1) % len(names)]
        third = names[(index + 2) % len(names)]
        tasks = ('签到', '发资料', '拍照', '整理书架', '检查门窗', '记录时间')
        a, b, c = (
            tasks[index % len(tasks)],
            tasks[(index + 1) % len(tasks)],
            tasks[(index + 2) % len(tasks)],
        )
        state = {'roles': {a: first, b: second, c: third}}
        question = (
            '现在谁负责什么？'
            if split == 'train'
            else '请汇总当前角色分工。'
        )
        examples.append(_example(
            'role',
            _state_prompt(state, question),
            f'{first}{a}，{second}{b}，{third}{c}。',
        ))
    for index in range(48):
        item = items[(index + 1) % len(items)]
        state = {
            'facts': {'purchase': f'{index + 2}斤{item}'},
        }
        question = (
            '最终买什么和数量？'
            if split == 'train'
            else '最后购买项和数量是什么？'
        )
        examples.append(_example(
            'item',
            _state_prompt(state, question),
            f'{index + 2}斤{item}。',
        ))
    return {
        'format': 'spora-state-response-v1',
        'scope': 'Explicit structured state to natural-language response only.',
        'split': split,
        'examples': examples,
        'questions': len({
            message['content']
            for example in examples
            for message in example['messages']
            if message['role'] == 'user'
        }),
    }


def write_json(path, payload):
    path.write_text(
        json.dumps(payload, ensure_ascii=False, sort_keys=True, indent=2) + '\n',
        encoding='utf-8',
    )


def main():
    train = build('train')
    dev = build('dev')
    train_questions = {
        message['content']
        for example in train['examples']
        for message in example['messages']
        if message['role'] == 'user'
    }
    dev_questions = {
        message['content']
        for example in dev['examples']
        for message in example['messages']
        if message['role'] == 'user'
    }
    if train_questions & dev_questions:
        raise ValueError('State-response train and dev prompts overlap')
    write_json(TRAIN, train)
    write_json(DEV, dev)
    heldout = {
        'scope': 'Explicit state-to-language heldout suite.',
        'scenarios': [
            {
                'name': f'state-response-{index:03d}',
                'turns': [{
                    'question': example['messages'][0]['content'],
                    'required': [re.escape(example['messages'][1]['content'])],
                    'forbidden': [],
                }],
            }
            for index, example in enumerate(dev['examples'])
        ],
    }
    write_json(HELDOUT, heldout)
    manifest = {
        'format': 'spora-state-response-manifest-v1',
        'train_sha256': sha256(TRAIN.read_bytes()).hexdigest(),
        'dev_sha256': sha256(DEV.read_bytes()).hexdigest(),
        'train_examples': len(train['examples']),
        'dev_examples': len(dev['examples']),
        'heldout_sha256': sha256(HELDOUT.read_bytes()).hexdigest(),
        'heldout_scenarios': len(heldout['scenarios']),
        'exact_prompt_overlap': 0,
    }
    write_json(MANIFEST, manifest)
    print(json.dumps(manifest, ensure_ascii=False, sort_keys=True))


if __name__ == '__main__':
    main()
