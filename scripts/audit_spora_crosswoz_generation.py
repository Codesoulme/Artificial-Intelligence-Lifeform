"""Compare actual generation on revised facts from the official CrossWOZ test split."""

import argparse
from collections import Counter
import json
from pathlib import Path
import re
from time import perf_counter
from unicodedata import normalize
from zipfile import ZipFile

from scripts.audit_spora_chat_backbones import FILES, reply
from scripts.audit_spora_fresh_dialogue import digest
from scripts.benchmark_spora_recurrent_dialogue import encode, extend_positions, using
from scripts.deepseek_local_baseline import MODEL, AutoTokenizer, torch
from scripts.deepseek_spora_full_stream_loader import load_full_streamed
from scripts.train_spora_recurrent_counterfactual import store_json
from spora.integrated_checkpoint import load_integrated_runtime
from spora.language_training import frozen_digest
from spora.research_recurrent_decode import load_recurrent_replacements


POSITIONS = 2048
BUDGET = 96
REVISIONS = (
    # Dialogue, domain, changed message and field, retained message and field, new value.
    ('11829', '餐馆', 1, '评分', 5, '电话', '4.1分'),
    ('7', '餐馆', 9, '评分', 11, '地址', '4.2分'),
    ('11564', '餐馆', 5, '评分', 7, '电话', '4.8分'),
    ('7985', '酒店', 1, '评分', 3, '电话', '4.1分'),
    ('3009', '景点', 1, '评分', 3, '地址', '4.9分'),
    ('9241', '餐馆', 5, '人均消费', 7, '营业时间', '136元'),
    ('4768', '餐馆', 5, '人均消费', 7, '电话', '123元'),
    ('9732', '餐馆', 1, '人均消费', 3, '地址', '158元'),
)
INTERLUDE = (
    ('顺便聊句别的。家里几本菜谱总是摊在厨房桌上，我想做一个简单的小架子，应该先量什么？',
     '先量最宽的菜谱，再量桌面可以留给架子的宽度和深度。还要想一下菜谱是站着放还是平放。'),
    ('书页容易卷怎么办？它们常放在窗边，晒得到太阳，我偶尔会翻着书做菜。',
     '可以把书放在离窗稍远的干燥处，用书挡把书保持直立。做饭时用书夹固定当页，收起来再解开。'),
    ('想用旧木箱做这个架子，我还想加一块能拆下来的隔板。怎么知道它放得稳不稳？',
     '先在平面上检查箱子是否晃动。装好隔板后把书分次放进去，留意隔板的支撑边和箱体重心。'),
    ('如果桌子本身很窄，还想腾点位置切菜，这些书还有哪里可以放？',
     '可以考虑不用时收回低处的柜子，或选一面容易够到的墙，拿取后再把书放回去。'),
)
OPEN_CASES = (
    ('钥匙交接', ('请写一句待办：在柳湾站收钥匙，回办公室交给值班员。',
              '值班员改成图书管理员，领取位置照旧。', '把所有现行安排写成一句待办。'),
     '请写一句待办：在柳湾站收钥匙，回办公室交给图书管理员。',
     ('柳湾站', '钥匙', '办公室', '图书管理员'), ('值班员',)),
    ('会议材料', ('给陶老师写一句通知：周四前交演讲稿，交到东侧接待处。',
              '地点改成松庭馆，日期先不动。', '日期再延到周六。只给最终通知。'),
     '请给陶老师写一句通知：周六前交演讲稿，交到松庭馆。',
     ('陶老师', '周六', '演讲稿', '松庭馆'), ('周四', '东侧接待处')),
    ('便签改版', ('写张借用望远镜的便签，写明取用和归还都在值守室。',
              '归还位置改为蓝灯柜，取用位置不变。', '直接给新的便签，分别写明从哪取、还到哪。'),
     '写张借用望远镜的便签：从值守室取用，到蓝灯柜归还。直接给便签。',
     ('望远镜', '值守室', '蓝灯柜'), ()),
    ('未确认地址', ('帮我写一条寄送提醒。新地址还没确认，旧地址是杉桥巷。',
               '旧地址已不能用，等新地址确认。', '现在可以寄了吗？请明确回答。'),
     '旧寄送地址已作废，新地址尚未确认。现在可以寄了吗？请明确回答。',
     (('不能', '暂缓', '不可以', '等新地址', '先不要', '暂不'),), ()),
)


def normalized(text):
    return re.sub(r'[\s,，。;；\-–—]+', '', normalize('NFKC', text))


def includes(text, evidence):
    options = (evidence,) if isinstance(evidence, str) else evidence
    return any(normalized(option) in text for option in options)


def score(answer, required, forbidden):
    text = normalized(answer['answer'])
    present = [includes(text, evidence) for evidence in required]
    stale = [includes(text, evidence) for evidence in forbidden]
    return {'required': present, 'forbidden_present': stale,
            'passed': all(present) and not any(stale) and answer['eos']}


def observed(messages, index, domain, field):
    message = messages[index]
    values = [value for act, entity, slot, value in message['dialog_act']
              if (act, entity, slot) == ('Inform', domain, field)]
    if (message['role'] != 'sys' or len(values) != 1
            or not isinstance(values[0], str) or values[0] not in message['content']):
        raise ValueError(f'Expected exactly one visible {domain} {field} at message {index}')
    return values[0]


def load_revisions(archive):
    with ZipFile(archive) as source:
        dialogues = json.loads(source.read('test.json'))
    rows = []
    for key, domain, old_index, field, keep_index, keep_field, new in REVISIONS:
        messages = dialogues[key]['messages'][:keep_index + 1]
        old = observed(messages, old_index, domain, field)
        keep = observed(messages, keep_index, domain, keep_field)
        expected_roles = ['usr', 'sys'] * (len(messages) // 2)
        if [message['role'] for message in messages] != expected_roles:
            raise ValueError(f'Expected a complete user/assistant prefix for {key}')
        history = [(user['content'], reply['content'])
                   for user, reply in zip(messages[::2], messages[1::2], strict=True)]
        if any(normalized(new) in normalized(message['content']) for message in messages):
            raise ValueError(f'The new value already occurred before the revision in {key}')
        correction = (f'更正一下刚才说的{domain}资料：{field}应当是{new}，其他信息照旧。', '明白。')
        question = f'麻烦一句话告诉我这处{domain}现在的{field}和{keep_field}。'
        resolved = f'这处{domain}现行资料中，{field}是{new}，{keep_field}是{keep}。{question}'
        rows.append({'dialogue': key, 'prefix': history, 'correction': correction, 'question': question,
                     'resolved': resolved, 'new': new, 'keep': keep, 'old': old})
    return rows


def evaluate(label, model, tokenizer, revisions, ordinary):
    def run(history, question, required=(), forbidden=()):
        messages = [{'role': role, 'content': text} for user, assistant in history
                    for role, text in (('user', user), ('assistant', assistant))]
        ids = encode(tokenizer, [*messages, {'role': 'user', 'content': question}])
        if len(ids) + BUDGET > POSITIONS:
            raise ValueError(f'{label} exceeded the full-history position budget')
        output = reply(model, tokenizer, messages, question, device='cuda', deepseek=True,
                       limit=BUDGET, eos=[tokenizer.eos_token_id], expected_prompt=ids)
        return {'question': question, **output, 'score': score(output, required, forbidden)}

    revisions_out = []
    for case in revisions:
        prefix = case['prefix']
        correction = case['correction']
        question = case['question']
        expected = (case['new'], case['keep'])
        stale = (case['old'],)
        conditions = {
            'near': run([*prefix, correction], question, expected, stale),
            'distant_unchanged': run([*prefix, *INTERLUDE, correction], question, expected, stale),
            'resolved': run([], case['resolved'], expected, stale),
        }
        revisions_out.append({'case': case, 'conditions': conditions})
        print(label, 'CrossWOZ', case['dialogue'], {k: v['score']['passed'] for k, v in conditions.items()},
              flush=True)

    open_out = []
    for name, turns, resolved, required, forbidden in ordinary:
        history, rollout = [], []
        for question in turns[:-1]:
            result = run(history, question)
            rollout.append(result)
            history.append((question, result['answer']))
        question = turns[-1]
        conditions = {
            'rollout': run(history, question, required, forbidden),
            'fixed_replies': run([(text, '收到。') for text in turns[:-1]], question, required, forbidden),
            'resolved': run([], resolved, required, forbidden),
        }
        open_out.append({'case': name, 'required': required, 'forbidden': forbidden,
                         'prefix_rollout': rollout, 'conditions': conditions})
        print(label, name, {k: v['score']['passed'] for k, v in conditions.items()}, flush=True)

    summary = {}
    for name, rows in (('revisions', revisions_out), ('ordinary', open_out)):
        if not rows:
            continue
        summary[name] = {}
        for condition in rows[0]['conditions']:
            totals = Counter()
            for row in rows:
                result = row['conditions'][condition]
                checks = result['score']
                totals['passed'] += checks['passed']
                totals['all_required'] += all(checks['required'])
                totals['stale_present'] += any(checks['forbidden_present'])
                totals['eos'] += result['eos']
                if name == 'revisions':
                    totals['new_value'] += checks['required'][0]
                    totals['unchanged_value'] += checks['required'][1]
            summary[name][condition] = dict(totals)
    return {'summary': summary, 'revisions': revisions_out, 'ordinary': open_out}


@torch.inference_mode()
def main(args):
    args.output.mkdir(parents=True, exist_ok=False)
    started = perf_counter()
    torch.set_num_threads(2)
    torch.cuda.reset_peak_memory_stats()
    paths = (Path(__file__), args.archive, args.checkpoint, *(MODEL / name for name in FILES),
             *(directory / name for directory in args.candidates for name in ('attention.pt', 'comparison.json')))
    sources = {path: digest(path) for path in paths}
    revisions = load_revisions(args.archive)
    tokenizer = AutoTokenizer.from_pretrained(MODEL, local_files_only=True, trust_remote_code=False)
    base = load_full_streamed()
    arms = {}
    if not args.single_layers:
        native = evaluate('native', base, tokenizer, revisions, OPEN_CASES)
        store_json(args.output / 'native.json', native)
        arms['native'] = native['summary']

    base.lm_head.to('cpu')
    native_rotary = base.model.rotary_emb
    runtime = load_integrated_runtime(args.checkpoint, base, MODEL, disposable_base=True)
    decoder = runtime.decoder.eval().requires_grad_(False)
    if decoder.position_table_max_position < POSITIONS:
        extend_positions(decoder, native_rotary, POSITIONS)
    individual = frozen_digest(runtime.organism, runtime.state)
    replacements = load_recurrent_replacements(decoder, args.candidates, sources[args.checkpoint])
    if tuple(replacements) != (19, 22):
        raise ValueError('Expected the two recurrent layers used by the version-chat launcher')
    torch.cuda.empty_cache()
    base.lm_head.to(base.device)
    layouts = ({f'layer{index}': {index: layer} for index, layer in replacements.items()}
               if args.single_layers else {'parent': {}, 'recurrent': replacements})
    ordinary = () if args.single_layers else OPEN_CASES
    for label, layout in layouts.items():
        with using(layout, 'recurrent'):
            result = evaluate(label, decoder, tokenizer, revisions, ordinary)
        store_json(args.output / f'{label}.json', result)
        arms[label] = result['summary']

    if (frozen_digest(runtime.organism, runtime.state) != individual
            or any(digest(path) != value for path, value in sources.items())):
        raise ValueError('An input file or the reconstructed individual changed during evaluation')
    store_json(args.output / 'result.json', {
        'arms': arms,
        'sources': {str(path): value for path, value in sources.items()}, 'individual_sha256': individual,
        'layers': tuple(replacements), 'budget': BUDGET, 'positions': POSITIONS,
        'seconds': perf_counter() - started, 'peak_cuda_bytes': torch.cuda.max_memory_allocated(),
    })


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('archive', type=Path)
    parser.add_argument('checkpoint', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('candidates', nargs=2, type=Path)
    parser.add_argument('--single-layers', action='store_true', help='Run the two single-replacement controls')
    main(parser.parse_args())
