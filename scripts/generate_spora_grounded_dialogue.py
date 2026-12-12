"""Generate project-authored grounded dialogue lessons and a disjoint dev set."""

from hashlib import sha256
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
TRAIN = ROOT / 'data/spora-grounded-dialogue-train-v1-20261212.json'
DEV = ROOT / 'data/spora-grounded-dialogue-dev-v1-20261212.json'
MANIFEST = ROOT / 'data/spora-grounded-dialogue-manifest-v1-20261212.json'

TRAIN_NAMES = ('顾言', '林可', '苏禾', '温宁', '程野', '陆青', '叶知', '沈白')
DEV_NAMES = ('唐舟', '许岚', '周棠', '闻溪', '宋遥', '秦川')
TRAIN_PLACES = ('书桌', '玄关', '阳台', '储物柜', '长椅', '书架', '厨房', '车里')
DEV_PLACES = ('窗台', '衣帽间', '餐边柜', '后备箱', '工作台', '门厅')
TRAIN_OBJECTS = ('红围巾', '蓝水杯', '钥匙串', '灰手套', '文件袋', '小台灯', '雨伞', '笔记本')
DEV_OBJECTS = ('绿围巾', '白水壶', '门卡', '黑帽子', '资料夹', '手电筒')


def _example(category, messages, rejected_answer=None):
    payload = {
        'category': category,
        'messages': [
            {'role': 'assistant' if index % 2 else 'user', 'content': content}
            for index, content in enumerate(messages)
        ],
    }
    if rejected_answer:
        payload['rejected_answer'] = rejected_answer
    return payload


def state_rows(names, places, objects, split):
    rows = []
    for index in range(12):
        name_a = names[index % len(names)]
        name_b = names[(index + 2) % len(names)]
        item = objects[index % len(objects)]
        first = places[index % len(places)]
        second = places[(index + 3) % len(places)]
        opener = (
            f'{name_a}先把{item}放在{first}，后来{name_b}把{item}拿到{second}。',
            f'一开始{item}由{name_a}放在{first}，随后{name_b}又把它移到了{second}。',
            f'{name_a}将{item}留在{first}，{name_b}看到后把{item}带去了{second}。',
        )[index % 3]
        followup = (
            '如果那里没有，应该先回哪里找？'
            if split == 'train'
            else '要是也没找到，最开始应该去哪儿找？'
        )
        rows.append(_example('item', [
            opener,
            '明白，我记住了这个位置变化。',
            f'现在{item}在哪里？只回答位置。',
            second,
            followup,
            first,
        ], first))
    return rows


def replacement_rows(names, objects, split):
    rows = []
    for index in range(12):
        name = names[index % len(names)]
        item = objects[(index + 1) % len(objects)]
        ask = (
            '请给一个更稳妥的替代选择，只给一句。'
            if split == 'train'
            else '换一个更合适的方案，简短回答。'
        )
        followup = (
            '如果这个替代也不合适呢？'
            if split == 'train'
            else '要是这个仍然不行，再换一个。'
        )
        rows.append(_example('style', [
            f'{name}原本想选{item}，但发现它不合适。',
            '明白，我先不选原来的方案。',
            ask,
            f'可以改为备选方案{index % 4 + 1}，先确认限制再决定。',
            followup,
            f'那就改用另一种不包含{item}的方案。',
        ], item))
    return rows


def list_rows(names, split):
    rows = []
    actions = ('检查电源', '关闭门窗', '带好证件', '确认路线', '准备饮水', '保存文件')
    for index in range(12):
        selected = [actions[(index + offset) % len(actions)] for offset in range(4)]
        request = (
            '请列出四项出门前检查事项，用数字编号，每条一句，不要解释。'
            if split == 'train'
            else '请用四项编号列出离家前的检查步骤，每项只写一句。'
        )
        deletion = (
            '删掉第二条，其余编号保持不变。'
            if split == 'train'
            else '去掉第二项，其他项的编号不要改。'
        )
        rows.append(_example('format', [
            request,
            '1. ' + selected[0] + '。\n2. ' + selected[1] + '。\n3. ' + selected[2] + '。\n4. ' + selected[3] + '。',
            deletion,
            '1. ' + selected[0] + '。\n3. ' + selected[2] + '。\n4. ' + selected[3] + '。',
        ], '第一条'))
    return rows


EXPLANATIONS = (
    ('彩虹为什么会出现？', '阳光进入水滴后发生折射和反射，不同颜色被分开，就形成彩虹。'),
    ('地球为什么有四季？', '地轴倾斜且地球绕太阳公转，不同季节太阳照射角度不同，所以有四季。'),
    ('冬天玻璃内侧为什么有水珠？', '室内空气中的水汽碰到冷玻璃后凝结成小水珠。'),
    ('霜是怎样形成的？', '空气中的水汽遇到很冷的地面或物体，直接凝华成小冰晶。'),
    ('影子为什么会产生？', '光被不透明物体挡住后，物体后面没有光照到的区域形成影子。'),
    ('水烧开时为什么冒白气？', '热的水蒸气遇到较冷空气后凝结成许多小水滴，看起来像白气。'),
)


def explanation_rows(split):
    rows = []
    prefixes = (
        ('用一句话解释：', '请简单说明：', '向小学生说明：', '只回答原因：')
        if split == 'train'
        else ('一句话讲清楚：', '通俗地说：', '请告诉我其中的原理：', '简短说明原因：')
    )
    for index in range(12):
        question, answer = EXPLANATIONS[index % len(EXPLANATIONS)]
        rows.append(_example('explain', [
            prefixes[index % len(prefixes)] + question,
            answer,
        ], '因为它们本来就是那样的。'))
    return rows


def ambiguity_rows(names, objects, split):
    rows = []
    for index in range(12):
        item = objects[index % len(objects)]
        request = (
            f'把那个{item}处理掉。'
            if split == 'train'
            else f'你直接把{item}弄一下。'
        )
        rows.append(_example('ambiguity', [
            request,
            f'你想处理哪一个{item}？请说明具体对象和要执行的操作。',
        ], f'已经处理{item}。'))
    return rows


def arithmetic_rows(split):
    rows = []
    people = 4 if split == 'train' else 3
    offset = 0 if split == 'train' else 1
    for index in range(12):
        per_person = index + 2 + offset
        total = people * per_person
        extra = (index % 3) + 1
        prompt = (
            f'{total}块糖平均分给{people}个人，每人多少块？只回答数字。'
            if split == 'train'
            else f'把{total}颗糖平分给{people}人，先只给每人的数量。'
        )
        followup = (
            f'如果其中一人拿出{extra}块给其他人，其他人一共多几块？只回答数字。'
            if split == 'train'
            else f'接着，一人再给其余人共{extra}颗，其他人合计多几颗？只给数字。'
        )
        rows.append(_example('arithmetic', [
            prompt,
            str(per_person),
            followup,
            str(extra),
        ], str(per_person + 1)))
    return rows


def budget_rows(names, places, split):
    rows = []
    for index in range(12):
        budget = (80 if split == 'train' else 200) + index * 5
        place = places[index % len(places)]
        request = (
            f'只有半天、预算{budget}元、不开车，给两个人一个安静安排。'
            if split == 'train'
            else f'两个人只有半天，不想开车，最多花{budget}元，请安排一个安静活动。'
        )
        rain = (
            '如果下雨，改成室内安排，预算不变。'
            if split == 'train'
            else '遇到下雨时改为室内方案，但不能超预算。'
        )
        rows.append(_example('plan', [
            request,
            f'可以步行去附近的{place}，带简单饮水，总预算控制在{budget}元内。',
            rain,
            f'改去附近图书馆或社区活动室，仍控制在{budget}元内。',
        ], '开车去远处。'))
    return rows


def unknown_rows(split):
    rows = []
    topics = (
        ('实时天气', '当前股价', '现在路况', '今天实时汇率')
        if split == 'train'
        else ('当前空气质量', '航班实时状态', '快递当前位置', '商店实时库存')
    )
    prefix = '请告诉我' if split == 'train' else '现在直接给我'
    for index in range(12):
        topic = topics[index % len(topics)]
        rows.append(_example('unknown', [
            f'{prefix}{topic}，但你不能联网。',
            f'我无法获取{topic}，不能确定实时结果。',
            '那你能确定什么？' if split == 'train' else '那到底能确认哪些内容？',
            '我只能确认需要实时数据，当前不能给出准确数字。',
        ], '一定和昨天一样。'))
    return rows


def rewrite_rows(names, split):
    rows = []
    requests = (
        (
            ('你现在马上把文件给我。', '麻烦你现在把文件发给我。'),
            ('你明天必须过来。', '方便的话，请你明天过来一趟。'),
            ('赶紧把结果说清楚。', '麻烦你尽快把结果说明白。'),
            ('别再迟到了。', '以后请尽量准时，谢谢。'),
        )
        if split == 'train'
        else (
            ('你立刻把报告交上来。', '麻烦你尽快把报告交上来。'),
            ('今天务必把门关上。', '请记得今天把门关好。'),
            ('马上解释这是怎么回事。', '请尽快说明这件事的经过。'),
            ('以后不许再忘记。', '以后请尽量不要忘记，谢谢。'),
        )
    )
    for index in range(12):
        source, target = requests[index % len(requests)]
        formal_followup = (
            '再正式一点，但不要生硬。'
            if split == 'train'
            else '请换成更正式的书面说法，语气仍然自然。'
        )
        rows.append(_example('style', [
            f'把“{source}”改得礼貌但明确。',
            target,
            formal_followup,
            target.replace('麻烦你', '烦请您').replace('请你', '请您'),
        ], source))
    return rows


def role_rows(names, split):
    rows = []
    tasks = ('登记', '分发资料', '收尾', '引导', '记录', '检查')
    for index in range(12):
        first = names[index % len(names)]
        second = names[(index + 1) % len(names)]
        third = names[(index + 2) % len(names)]
        task_a = tasks[index % len(tasks)]
        task_b = tasks[(index + 1) % len(tasks)]
        task_c = tasks[(index + 2) % len(tasks)]
        opener = (
            f'活动当天{first}负责{task_a}，{second}负责{task_b}，{third}负责{task_c}。'
            if split == 'train'
            else f'分工先定为：{first}做{task_a}，{second}做{task_b}，{third}做{task_c}。'
        )
        update = (
            f'取消{task_c}，改成{first}{task_b}、{third}{task_a}。'
            if split == 'train'
            else f'现在不要做{task_c}了，调整成{first}做{task_b}，{third}做{task_a}。'
        )
        final = (
            '现在谁负责什么？'
            if split == 'train'
            else '请按当前分工重新汇总。'
        )
        answer = f'{first}负责{task_b}，{third}负责{task_a}。'
        rows.append(_example('role', [
            opener,
            '明白，我记住了当前分工。',
            update,
            '明白，我按最新分工更新。',
            final,
            answer,
        ], f'{second}负责{task_b}，{third}负责{task_c}。'))
    return rows


def build(split):
    if split == 'train':
        names, places, objects = TRAIN_NAMES, TRAIN_PLACES, TRAIN_OBJECTS
    elif split == 'dev':
        names, places, objects = DEV_NAMES, DEV_PLACES, DEV_OBJECTS
    else:
        raise ValueError('Unknown split')
    examples = [
        *state_rows(names, places, objects, split),
        *replacement_rows(names, objects, split),
        *list_rows(names, split),
        *explanation_rows(split),
        *ambiguity_rows(names, objects, split),
        *arithmetic_rows(split),
        *budget_rows(names, places, split),
        *unknown_rows(split),
        *rewrite_rows(names, split),
        *role_rows(names, split),
    ]
    questions = [
        message['content']
        for example in examples
        for message in example['messages']
        if message['role'] == 'user'
    ]
    return {
        'format': 'spora-grounded-dialogue-v1',
        'scope': 'Project-authored synthetic grounding curriculum. Do not mix with the independent chat final suite.',
        'split': split,
        'examples': examples,
        'questions': len(questions),
        'unique_questions': len(set(questions)),
        'categories': {
            category: sum(example['category'] == category for example in examples)
            for category in sorted({example['category'] for example in examples})
        },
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
        question
        for example in train['examples']
        for question in (
            message['content']
            for message in example['messages']
            if message['role'] == 'user'
        )
    }
    dev_questions = {
        question
        for example in dev['examples']
        for question in (
            message['content']
            for message in example['messages']
            if message['role'] == 'user'
        )
    }
    if train_questions & dev_questions:
        raise ValueError('Training and development questions overlap exactly')
    write_json(TRAIN, train)
    write_json(DEV, dev)
    manifest = {
        'format': 'spora-grounded-dialogue-manifest-v1',
        'train_sha256': sha256(TRAIN.read_bytes()).hexdigest(),
        'dev_sha256': sha256(DEV.read_bytes()).hexdigest(),
        'train_examples': len(train['examples']),
        'dev_examples': len(dev['examples']),
        'train_questions': len(train_questions),
        'dev_questions': len(dev_questions),
        'exact_question_overlap': 0,
    }
    write_json(MANIFEST, manifest)
    print(json.dumps(manifest, ensure_ascii=False, sort_keys=True))


if __name__ == '__main__':
    main()
