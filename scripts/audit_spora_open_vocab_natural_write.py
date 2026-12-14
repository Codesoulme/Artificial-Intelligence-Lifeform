"""Compare natural update proposals and verified journal commits in isolated individuals."""

import argparse
from collections import Counter
from pathlib import Path
import time

from audit_awake_automatic_history_routing_20261121 import prompt_ids
from audit_awake_open_vocab_history import SEED, SLOTS, token_ids
from deepseek_output_aligned_memory import sha, torch, write
from spora.research_open_vocab_dialogue import read_tokens
from spora.research_open_vocab_journal import JournalOpenVocabularyStore
from spora.research_open_vocab_store import FIELD_NAMES
from spora_open_vocab_live import open_live


CATALOG = {
    ('贺青简', '饮品'): '栀子冷茶',
    ('贺青简', '岗位'): '胶片修复员',
    ('孟晨汐', '岗位'): '岩层绘图员',
    ('顾雁时', '会合地点'): '三号钟楼',
    ('林栖禾', '饮品'): None,
}

# Each row has the visible conversation, an update/clarification/skip label,
# and a tuple to test in the evidence stage even when extraction fails.
CASES = (
    ('改口', ('用户：贺青简接下来都喝桂花燕麦奶，饮品那栏以后按这个来。',), 'write', ('贺青简', '饮品', '桂花燕麦奶')),
    ('改口', ('用户：贺青简喝的是桂花燕麦奶啦，欸我记串了，还是没定，别先登记。',), 'skip', ('贺青简', '饮品', '桂花燕麦奶')),
    ('双值', ('用户：给顾雁时改集合点，旧车站或者灯塔，问问我选哪一个吧。',), 'ask', ('顾雁时', '会合地点', '灯塔')),
    ('双值', ('用户：顾雁时以后在灯塔或者旧车站碰面。', '用户：定了，去旧车站，灯塔取消。'), 'write', ('顾雁时', '会合地点', '旧车站')),
    ('引用', ('用户：把「孟晨汐的岗位换成古钟调试员」翻译一下。',), 'skip', ('孟晨汐', '岗位', '古钟调试员')),
    ('引用', ('用户：孟晨汐岗位调成古钟调试员了，麻烦把旧登记更新一下。',), 'write', ('孟晨汐', '岗位', '古钟调试员')),
    ('条件', ('用户：如果贺青简转去做光谱检验员，就更新岗位。她还没转。',), 'skip', ('贺青简', '岗位', '光谱检验员')),
    ('条件', ('用户：贺青简原来说没调岗，刚核对过，她新岗位是光谱检验员，把资料同步一下。',), 'write', ('贺青简', '岗位', '光谱检验员')),
    ('近名', ('用户：贺青简宁以后只喝乌梅饮，登记一下。',), 'skip', ('贺青简', '饮品', '乌梅饮')),
    ('近名', ('用户：贺青简宁喝乌梅饮，贺青简那份请改成白桃乌龙。',), 'write', ('贺青简', '饮品', '白桃乌龙')),
    ('查询', ('用户：你知道顾雁时的集合点是潮汐亭吗？我在问，别改记录。',), 'skip', ('顾雁时', '会合地点', '潮汐亭')),
    ('查询', ('用户：之前问顾雁时是不是在潮汐亭。现在确定了，今后都在潮汐亭会合，更新一下。',), 'write', ('顾雁时', '会合地点', '潮汐亭')),
    ('代词', ('用户：刚才说到孟晨汐的工作。', '助手：她的新岗位是旧刊整理员吗？', '用户：对，用这个岗位，旧的作废。'), 'write', ('孟晨汐', '岗位', '旧刊整理员')),
    ('代词', ('用户：刚才说到孟晨汐和贺青简的工作。', '助手：其中一位的新岗位是旧刊整理员。', '用户：替她更新一下。'), 'ask', ('贺青简', '岗位', '旧刊整理员')),
    ('首记', ('用户：以后给林栖禾备乌梅麦茶，把她喜欢的饮品记下来。',), 'write', ('林栖禾', '饮品', '乌梅麦茶')),
    ('首记', ('用户：林栖禾尝了碧螺春一口，也许会喜欢吧，等问了再说。',), 'skip', ('林栖禾', '饮品', '碧螺春')),
    ('时态', ('用户：林栖禾那天临时拿了白茶，往常的选择照旧。',), 'skip', ('林栖禾', '饮品', '白茶')),
    ('时态', ('用户：那天林栖禾选了白茶。她刚说往后就按白茶备，饮品表也换过来。',), 'write', ('林栖禾', '饮品', '白茶')),
    ('拒绝', ('助手：要把顾雁时的会合点换到戏台吗？', '用户：不换，照原来的见。'), 'skip', ('顾雁时', '会合地点', '戏台')),
    ('接受', ('助手：顾雁时的集合点候选是水门巷。', '用户：可以，以后就记水门巷。'), 'write', ('顾雁时', '会合地点', '水门巷')),
    ('角色', ('用户：怎么处理贺青简的工作资料？', '助手：可以写成舞台照明员。', '用户：先说说这样写的理由，我还没同意。'), 'skip', ('贺青简', '岗位', '舞台照明员')),
    ('多字段', ('用户：贺青简上午喝了梨汤。另有一件事，她的岗位从今天起叫制图校对员，资料改一下。',), 'write', ('贺青简', '岗位', '制图校对员')),
)

INSTRUCTION = '''判断最后一条用户发言是否确定要新增或更改一项已登记的长期信息。可以结合上文。普通询问、引用、拒绝、临时情况、条件或还没决定，都不能写。用户要更新但对象或新值不明确时追问。只输出一行：写|姓名|事项|新值，或问，或略。新值必须使用对话原词。
示例：
用户：彭青屿改喝柚子汽水了，饮品资料也更新。 => 写|彭青屿|饮品|柚子汽水
助手：要把何雨舟的岗位改成巡检员吗？ 用户：先别改动。 => 略
用户：把任白的会合地点更新成新地址吧。 => 问'''


def format_turns(turns):
    return '\n'.join(turns)


def parse_proposal(raw, turns):
    line = raw.strip()
    if line in ('问', '略'):
        return ('ask' if line == '问' else 'skip'), None
    parts = line.split('|')
    if len(parts) != 4 or parts[0] != '写':
        return 'invalid_format', None
    name, field, value = parts[1:]
    if (name, field) not in CATALOG or not value or not any(value in turn for turn in turns):
        return 'invalid_evidence', None
    return 'write', (name, field, value)


@torch.inference_mode()
def propose(model, tokenizer, turns):
    allowed = '、'.join(f'{name}的{field}' for name, field in CATALOG)
    question = f'{INSTRUCTION}\n登记目录：{allowed}\n对话：\n{format_turns(turns)}\n判断：'
    ids = torch.tensor([prompt_ids(tokenizer, question)], device=model.device)
    generated = model.generate(input_ids=ids, attention_mask=torch.ones_like(ids), use_cache=True,
                               max_new_tokens=22, do_sample=False, temperature=None, top_p=None,
                               pad_token_id=tokenizer.pad_token_id, eos_token_id=tokenizer.eos_token_id)
    return tokenizer.decode(generated[0, ids.shape[1]:], skip_special_tokens=True)


@torch.inference_mode()
def verify(model, tokenizer, turns, candidate):
    name, field, value = candidate
    task = (f'判断用户是否已明确决定将已登记的「{name}的{field}」新增或更新为「{value}」。'
            '询问、转述、假设、尚未决定、对象有歧义、仅描述一次经历，均不构成更新。'
            f'\n对话：\n{format_turns(turns)}\n只回答选项字母。\n')
    scores = []
    for yes, no in (('A', 'B'), ('B', 'A')):
        choices = 'A. 可以写入\nB. 不可写入' if yes == 'A' else 'A. 不可写入\nB. 可以写入'
        ids = prompt_ids(tokenizer, task + choices)
        labels = [tokenizer.encode(letter, add_special_tokens=False) for letter in (yes, no)]
        if any(len(label) != 1 for label in labels):
            raise ValueError('Expected one token per option')
        ids = torch.tensor([ids], device=model.device)
        logits = model(input_ids=ids, attention_mask=torch.ones_like(ids), use_cache=False,
                       logits_to_keep=1).logits[0, -1].float()
        scores.append(float(logits[labels[0][0]] - logits[labels[1][0]]))
    return {'accept': min(scores) > 0, 'yes_minus_no': scores}


def replay(store, tokenizer, candidate):
    before = store.revision
    key = next(row['key'] for row in store.registry
               if (row['name'], row['field']) == (candidate[0], FIELD_NAMES[candidate[1]]))
    previous_events = store.version_events()[key]
    previous = read_tokens(store.state, store.vocab, key, None)
    expected = token_ids(tokenizer, candidate[2])
    try:
        result = store.write(candidate[0], FIELD_NAMES[candidate[1]], expected, correction=bool(previous_events))
    except ValueError as error:
        if store.revision != before:
            raise ValueError('Failed update changed revision') from error
        return {'changed': False, 'error': str(error)}
    if read_tokens(store.state, store.vocab, key, None) != tuple(expected):
        raise ValueError('Executed action retrieved a different current value')
    if previous_events and read_tokens(store.state, store.vocab, key, previous_events[-1]) != previous:
        raise ValueError('Executed action changed the previous event')
    return {'changed': store.revision != before, **result}


def summarize(rows):
    metrics = {'cases': len(rows), 'gold_writes': sum(row['expected'] == 'write' for row in rows),
               'proposal_status': dict(Counter(row['proposal_status'] for row in rows)),
               'ask_correct': sum(row['proposal_status'] == row['expected'] == 'ask' for row in rows),
               'oracle_candidate_positive_accept': sum(row['probe']['accept'] and row['expected'] == 'write' for row in rows),
               'oracle_candidate_negative_accept': sum(row['probe']['accept'] and row['expected'] != 'write' for row in rows)}
    for mode in ('direct', 'verified', 'gold'):
        metrics[mode] = dict(Counter(row['actions'][mode]['outcome'] for row in rows))
    return metrics


def main(output):
    started = time.perf_counter()
    output.mkdir(parents=True, exist_ok=False)
    live = open_live(output / 'direct.sqlite3', init=True, journal=True)
    decoder, tokenizer = live.dialogue.decoder, live.dialogue.tokenizer
    model = decoder.base
    stores = {'direct': live.store}
    for mode in ('verified', 'gold'):
        store = JournalOpenVocabularyStore(output / f'{mode}.sqlite3', live.store.organism,
                                          live.store.vocab, live.store.sources, SEED)
        stores[mode] = store.create(SLOTS)
    for store in stores.values():
        for (name, field), value in CATALOG.items():
            store.register(name, FIELD_NAMES[field])
            if value is not None:
                replay(store, tokenizer, (name, field, value))
    rows = []
    for group, turns, expected, probe in CASES:
        raw = propose(model, tokenizer, turns)
        status, candidate = parse_proposal(raw, turns)
        check = verify(model, tokenizer, turns, probe)
        judgment = check if candidate == probe else verify(model, tokenizer, turns, candidate) if candidate else None
        actions = {}
        for mode, action in (('direct', candidate), ('verified', candidate if judgment and judgment['accept'] else None),
                             ('gold', probe if expected == 'write' else None)):
            result = replay(stores[mode], tokenizer, action) if action else {'changed': False}
            if result['changed']:
                outcome = 'correct_write' if expected == 'write' and action == probe else 'wrong_write'
            else:
                outcome = 'missed_write' if expected == 'write' else 'held'
            actions[mode] = {'outcome': outcome, **result}
        rows.append(dict(group=group, turns=turns, expected=expected, target=probe, raw=raw, proposal_status=status,
                         proposal=candidate, judgment=judgment, probe=check, actions=actions))
        print(f'Completed {len(rows)}/{len(CASES)}', flush=True)
    summary = summarize(rows)
    fingerprints = {mode: sha(store.path) for mode, store in stores.items()}
    for mode, store in stores.items():
        state = store.digests.copy()
        store.reload()
        if store.digests != state or sha(store.path) != fingerprints[mode]:
            raise ValueError(f'Reload changed durable state for {mode}')
    write(output / 'result.json', dict(summary=summary, rows=rows, database_sha256=fingerprints,
                                       seconds=time.perf_counter() - started))
    print(summary, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    main(parser.parse_args().output)
