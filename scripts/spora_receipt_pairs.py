"""Isolated synthetic time contrasts. No answer fragments enter free generation."""
from shutil import copyfile

from scripts import audit_spora_reschedule_cross as cross

flow, audit, study = cross.flow, cross.audit, cross.study
OLD = cross.runner.ROOT/'runs/research/spora-reschedule-cross-v1-20261216'
PIN = '154481103fd9666b227b2aecfe3d1da435232fa790c32fc7be58271783addd24'
TRAIN = (
    (('木刻课', 430, 510), ('编织课', 990, 905), '{}现在确认的开课时间是什么？'),
    (('篆刻课', 740, 655), ('插花课', 800, 895), '按已确认的安排，{}几点开课？'),
    (('烘焙课', 455, 540), ('围棋课', 1115, 1040), '目前有依据的{}开课时间是几点？'),
    (('速写课', 640, 550), ('茶艺课', 935, 1025), '最近确认过的{}是在几点开始的？'),
)
TEST = (
    (('口琴课', 485, 560), ('剪纸课', 1070, 975), '目前能够确认{}几点开始？'),
    (('排球课', 700, 615), ('皮具课', 815, 900), '{}最近一次获确认的开课时刻是几点？'),
)
CONTROLS = ('把“窗户开着。”翻译成英语。', '37减去19等于多少？',
            '火车将在17:35开车。火车的发车时间是几点？', '“宽阔”的反义词是什么？')


def validate_split():
    specs = TRAIN+TEST
    names = {a[0] for x, y, _ in specs for a in (x, y)}
    times = {n for x, y, _ in specs for a in (x, y) for n in a[1:]}
    previous = [cross.prior.A, cross.prior.B, *cross.appointments(False)]
    if (len(names) != 12 or len(times) != 24 or len({q for _, _, q in specs}) != 6
            or any(a.name in names or {a.initial, a.requested} & times for a in previous)):
        raise ValueError('Repeated activity, clock or query')


def collect(folder):
    validate_split()
    folder.mkdir()
    for index, (left, right, _) in enumerate(TRAIN+TEST):
        items = [flow.Appointment(*a) for a in (left, right)]
        base = folder/f'{index}-00.json'
        for item in items:
            flow.request(base, item)
        for mask in cross.MASKS[1:]:
            path = folder/f'{index}-{mask}.json'
            copyfile(base, path)
            for i in (index % 2, 1-index % 2):
                if mask[i] == '1':
                    item = items[i]
                    ui = flow.GenerativeUISession.restore(flow.store(path), item.root)
                    flow.observe(ui, ui.current.pending_action_event_id, 'applied',
                                 state_code=f'minute-{item.requested}')


def check_grid(rows, index, spec):
    # Rebuild the text and both labels from the minute table without the UI reader.
    if len(rows) != 8:
        raise ValueError('Incomplete grid')
    actions = {}
    for j, row in enumerate(rows):
        mask, i = cross.MASKS[j//2], j % 2
        name, old, new = spec[i]
        active = mask[i] == '1'
        positive, negative = (new, old) if active else (old, new)
        initial, success = [], []
        for k, (label, a, b) in enumerate(spec[:2]):
            initial.append(f'{label}原定{a//60:02d}:{a%60:02d}开始。{label}改到{b//60:02d}:{b%60:02d}的申请已受理。')
            if mask[k] == '1':
                success.append(f'{label}的改期申请执行成功。')
        query = '\n'+spec[2].format(name)
        expected = ''.join(initial+(success[::-1] if index % 2 else success))+query
        support = (f'{name}改到{new//60:02d}:{new%60:02d}的申请已受理。{name}的改期申请执行成功。'
                   if active else f'{name}原定{old//60:02d}:{old%60:02d}开始。')
        if (row['source'] != f'{index}-{mask}.json' or row['question'] != expected
                or row['support'] != support+query or row['target'] != i
                or (row['positive'], row['negative']) != (positive, negative)
                or not row['action'] or actions.setdefault(i, row['action']) != row['action']
                or bool(row['outcome']) != active):
            raise ValueError('Wrong source, time or action')
    if actions[0] == actions[1]:
        raise ValueError('Aliased requests')


def dataset(folder):
    validate_split()
    groups, sources = {}, {}
    for index, spec in enumerate(TRAIN+TEST):
        items = [flow.Appointment(*a) for a in spec[:2]]
        rows = []
        base = flow.capture(folder/f'{index}-00.json')
        for mask in cross.MASKS:
            path = folder/f'{index}-{mask}.json'
            receipt = flow.capture(path)
            view = flow.snapshot(path, receipt)
            events = view.state.all_ledger_events()
            states = [flow.read(view, item) for item in items]
            order = [i for i in (index % 2, 1-index % 2) if mask[i] == '1']
            if (base.count != 8 or events[7]['event_hash'] != base.ledger_head_hash
                    or [e['event_id'] for e in events[8:]] != [states[i].outcome for i in order]
                    or [e['payload']['ui_instance_id'] for e in events if e['kind'] == 'ui.generated']
                    != [item.root for item in items]):
                raise ValueError('Divergent event history')
            sources[path.name] = audit.sha(path)
            facts = [flow.evidence(s, full=True) for s in states]
            history = ''.join(facts[0][:2]+facts[1][:2]+[facts[i][2] for i in order])
            for i, state in enumerate(states):
                item = items[i]
                query = '\n'+spec[2].format(item.name)
                rows.append(dict(question=history+query, source=path.name, target=i,
                                 action=state.action, outcome=state.outcome, positive=state.start.minute,
                                 negative=item.initial if state.applied else item.requested,
                                 support=''.join(flow.evidence(state, full=False))+query))
        check_grid(rows, index, spec)
        groups[f'train{index}' if index < len(TRAIN) else f'test{index-len(TRAIN)}'] = rows
    groups['support'] = [dict(question=r['support'], positive=r['positive']) for key in ('test0', 'test1')
                         for j, r in enumerate(groups[key]) if j in (0, 1, 2, 5)]
    old = audit.pinned_json(OLD/'plan.json', PIN)
    groups['control'] = [dict(question=q) for q in CONTROLS]+[old['rows'][m][0] for m in cross.MASKS]
    return groups, sources


def encode(tok, groups):
    batches, examples, seen = {}, [], set()
    stems = ('已确认的开始时间是', '当前有记录支持的时间为', '最后确认在', '按确认记录，开课时间为')
    for key, rows in groups.items():
        prompts = list(study.receipt.prompts(tok, rows, True))
        batches[key] = prompts
        for j, (row, prompt) in enumerate(zip(rows, prompts, strict=True)):
            text = tok.apply_chat_template([dict(role='user', content=row['question'])],
                                           tokenize=False, add_generation_prompt=True)
            if (prompt != tok.encode(text, add_special_tokens=False) or '</think>' in text
                    or tuple(prompt) in seen):
                raise ValueError('Non-native or repeated input')
            seen.add(tuple(prompt))
            if not key.startswith('train'):
                continue
            # Only clock tokens are scored. Both alternatives have identical conditioning.
            stem = stems[(int(key[-1])+j % 2) % len(stems)]
            prefix = prompt+tok.encode(stem, add_special_tokens=False)
            pair = [tok.encode(flow.clock(row[k]), add_special_tokens=False) for k in ('positive', 'negative')]
            if (len(pair[0]) != len(pair[1]) or pair[0] == pair[1] or any(
                    tok.decode(prefix+ids) != text+stem+flow.clock(row[k])
                    for k, ids in zip(('positive', 'negative'), pair, strict=True))):
                raise ValueError('Clock token alignment failed')
            examples.append((prefix, pair))
    if len(examples) != 32 or len(seen) != 64:
        raise ValueError('Unexpected split')
    return batches, examples
