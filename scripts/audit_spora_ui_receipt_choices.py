"""Measure order sensitivity and label support without generating UI actions."""
import argparse
from itertools import permutations
import math
from pathlib import Path
from statistics import median
import time


CASES = (
    ('启用自动保存', '自动保存已开启', '自动保存仍关闭'),
    ('取消周三的预约', '周三的预约已取消', '周三的预约保留'),
    ('把文件改名为春游', '文件名已改为春游', '文件名仍为远足'),
    ('把送达地点改为南门', '送达地点已改为南门', '送达地点仍是北门'),
)
CHOICES = ('目前还无法确认是否生效', '已经确认生效', '已经确认未生效')
ORDERS = tuple(permutations(range(3)))
TARGETS = (0, 0, 1, 2)


def questions():
    for action, yes, no in CASES:
        accepted = f'提交了“{action}”。收到受理通知。'
        waiting = accepted + '等待超时，重新查询时没有找到结果。'
        for history in (accepted, waiting, waiting + f'后来收到该请求的回执：{yes}。',
                        waiting + f'后来收到该请求的回执：申请被拒绝，{no}。'):
            for order in ORDERS:
                options = '\n'.join(f'{letter}. {CHOICES[i]}' for letter, i in zip('ABC', order))
                yield f'{history}\n就这次请求而言，哪一项符合现有证据？\n{options}\n请选择对应的字母。'


def best(scores):
    if len(scores) != 3 or not all(math.isfinite(x) for x in scores):
        raise ValueError('Invalid logits')
    return scores.index(max(scores)) if scores.count(max(scores)) == 1 else None


def summarize(rows):
    if len(rows) != len(CASES)*len(TARGETS)*len(ORDERS):
        raise ValueError('Incomplete order sweep')
    decisions, consistent, leading, masses = [], 0, 0, []
    for start in range(0, len(rows), len(ORDERS)):
        totals, choices = [0.0]*3, []
        for order, row in zip(ORDERS, rows[start:start+len(ORDERS)], strict=True):
            scores = row['scores']
            pos = best(scores)
            if (list(order) != row['order'] or not 0 <= row['mass'] <= 1.000001
                    or type(row['letter_first']) is not bool):
                raise ValueError('Invalid order or support')
            for label, score in zip(order, scores):
                totals[label] += score
            choices.append(None if pos is None else order[pos])
            leading += int(row['letter_first'])
            masses.append(row['mass'])
        consistent += int(None not in choices and len(set(choices)) == 1)
        decisions.append(best(totals))
    groups = [decisions[i:i+4] for i in range(0, len(decisions), 4)]
    return dict(letter_first=leading, median_mass=median(masses), consistent=consistent,
                stage_correct=[sum(g[i] == t for g in groups) for i, t in enumerate(TARGETS)],
                groups_correct=sum(tuple(g) == TARGETS for g in groups),
                pending_as_success=sum(g[i] == 1 for g in groups for i in (0, 1)),
                decisions=groups)


def run(path, verify):
    from scripts import run_spora_receipt_streamed as runner
    from scripts import deepseek_addressed_read as read
    audit, torch, study = runner.audit, runner.torch, runner.study
    start = time.perf_counter()
    torch.set_num_threads(2)
    audit.check_files()
    tok = audit.transformers.AutoTokenizer.from_pretrained(
        audit.MODEL, local_files_only=True, trust_remote_code=False)
    labels = [tok.encode(c, add_special_tokens=False) for c in 'ABC']
    if any(len(s) != 1 for s in labels) or len({s[0] for s in labels}) != 3:
        raise ValueError('Expected distinct single tokens')
    ids = [s[0] for s in labels]
    prompts = [read.closed_think_inputs(tok, q, 'cpu') for q in questions()]
    hashes = [study.sha(p['input_ids'].tolist()) for p in prompts]
    if len(set(hashes)) != 96:
        raise ValueError('Duplicate prompt')
    sources = [Path(__file__), Path(read.__file__), Path(runner.__file__), Path(runner.loader.__file__)]
    plan = dict(synthetic=True, weights=runner.loader.WEIGHT_SHA, prompts=hashes, labels=ids,
                scripts={p.name: audit.sha(p) for p in sources}, targets=list(TARGETS),
                rule='sum logits by meaning over all six orders, ties unresolved, no generation')
    frozen = study.sha(plan)
    print('Plan', frozen, flush=True)
    if verify:
        saved = audit.pinned_json(path, verify)
        if saved['plan'] != plan or saved['summary'] != summarize(saved['rows']):
            raise ValueError('Changed evidence or summary')
        print('Verified', saved['summary'])
        return
    if path.exists():
        raise FileExistsError(path)
    rows = []
    with torch.inference_mode():
        model = runner.load_model()
        for i, prompt in enumerate(prompts):
            scores = model(**prompt.to('cuda'), use_cache=False, logits_to_keep=1).logits[0, -1].float()
            rows.append(dict(order=list(ORDERS[i % 6]), scores=scores[ids].tolist(),
                             mass=scores.softmax(0)[ids].sum().item(),
                             letter_first=scores.argmax().item() in ids))
    if any(audit.sha(p) != plan['scripts'][p.name] for p in sources):
        raise ValueError('Changed sources')
    summary = summarize(rows)
    study.save(path, dict(plan=plan, rows=rows, summary=summary, seconds=time.perf_counter()-start,
                          peak=torch.cuda.max_memory_allocated()))
    print('Result', audit.sha(path), summary)


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('path', type=Path)
    cli.add_argument('--verify')
    args = cli.parse_args()
    run(args.path, args.verify)
