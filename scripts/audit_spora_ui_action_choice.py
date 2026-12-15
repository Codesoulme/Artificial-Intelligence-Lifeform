"""Offline replay of four-way action selection at a verified pre-withdrawal prefix."""

import argparse
import json
from pathlib import Path

import torch

from scripts import audit_spora_ui_action_memory as recall


capture = recall.capture
audit = recall.audit
pilot = recall.pilot
LABELS = pilot.SQL
FRESH = (
    ('越往后数值越大', '越往后数值越小', '让正数留下来', '让负数留下来'),
    ('由小到大整理', '由大到小整理', '排除所有非正数', '排除所有非负数'),
    ('末尾应该是最大的数', '末尾应该是最小的数', '我只要零以上的', '我只要零以下的'),
    ('别降序，改升序', '别升序，改降序', '不要负数和零', '不要正数和零'),
)


def cases():
    groups = tuple(capture.SINGLE) + FRESH
    items = [phrase for group in groups for phrase in group]
    if len(set(items)) != len(items) or set(items[16:]).intersection(capture.phrases()):
        raise ValueError('Repeated challenge')
    return items


def options(index):
    phrases = {}
    for example in index.examples:
        if example.label in phrases:
            raise ValueError('Multiple reference phrasings')
        phrases[example.label] = example.phrase
    if set(phrases) != set(LABELS):
        raise ValueError('Missing evidence for an action')
    return dict(names=LABELS, examples=tuple(phrases[k] for k in LABELS),
                combined=tuple(f'{k}（{phrases[k]}）' for k in LABELS))


def prompts(items, names):
    for phrase in ['N/A', *items]:
        for shift in range(4):
            choices = [f'{code}. {names[(i + shift) % 4]}' for i, code in enumerate('ABCD')]
            yield f'用户说：{phrase}。希望执行哪项操作？\n' + '\n'.join(choices) + '\n只答A、B、C或D。'


def collect(texts):
    from scripts.deepseek_local_baseline import MODEL
    from scripts.deepseek_addressed_read import closed_think_inputs
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(MODEL, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL, local_files_only=True, dtype=torch.float16, attn_implementation='sdpa',
    ).to('cuda').eval().requires_grad_(False)
    codes = [tokenizer.encode(s, add_special_tokens=False) for s in 'ABCD']
    if any(len(ids) != 1 for ids in codes):
        raise ValueError('Invalid choice tokens')
    indices = [ids[0] for ids in codes]
    results = []
    with torch.inference_mode():
        for start in range(0, len(texts), 8):
            batch = [closed_think_inputs(tokenizer, text, 'cpu')['input_ids'][0]
                     for text in texts[start:start+8]]
            ids = torch.nn.utils.rnn.pad_sequence(batch, batch_first=True).cuda()
            lengths = torch.tensor([len(v) for v in batch], device='cuda')
            mask = torch.arange(ids.shape[1], device='cuda')[None] < lengths[:, None]
            last = model.model(input_ids=ids, attention_mask=mask.long(), use_cache=False).last_hidden_state
            scores = model.lm_head(last[torch.arange(len(batch)), lengths-1])[:, indices]
            results.extend(scores.float().tolist())
    return results


def select(scores, calibrate):
    if scores.ndim != 3 or scores.shape[1:] != (4, 4) or not torch.isfinite(scores).all():
        raise ValueError('Invalid choice scores')
    queries = scores[1:] - scores[:1] if calibrate else scores[1:]
    # Move code scores back to catalog order before combining rotations.
    aligned = torch.stack([queries[:, shift].roll(shift, dims=1) for shift in range(4)], dim=1)
    mean = aligned.mean(dim=1)
    result = [int(v.argmax()) if (v == v.max()).sum() == 1 else None for v in mean]
    stable = [bool(((row == row.amax(dim=1, keepdim=True)).sum(dim=1) == 1).all()
                   and (row.argmax(dim=1) == k).all()) if k is not None else False
              for row, k in zip(aligned, result, strict=True)]
    return result, stable


def summarize(labels, stable):
    if len(labels) != 32 or len(stable) != len(labels):
        raise ValueError('Expected two groups of 16 actions')
    correct = [i % 4 == v for i, v in enumerate(labels)]
    return [dict(exact=sum(correct[start:start+16]),
                 opposite_pairs=sum(correct[i] and correct[i+1] for i in range(start, start+16, 2)),
                 stable_correct=sum(stable[i] and correct[i] for i in range(start, start+16)))
            for start in (0, 16)]


def run(source, spoken_dir, folder, verify):
    recall.run(source, spoken_dir, folder, verify=True)
    evidence = json.loads((spoken_dir / 'feedback' / 'evidence.json').read_bytes())
    active = evidence['stages']['learned']['active']
    samples = recall.observations(evidence['journal'])
    index = recall.memory.ActionMemory(LABELS, samples, active)
    choices = options(index)
    items = cases()
    texts = [t for names in choices.values() for t in prompts(items, names)]
    path = folder / 'choice.json'
    if verify:
        saved = json.loads(path.read_bytes())
        raw = saved['scores']
    else:
        if path.exists():
            raise FileExistsError(path)
        raw = collect(texts)
    if len(raw) != len(texts):
        raise ValueError('Missing choices')
    scores = torch.tensor(raw, dtype=torch.double).reshape(len(choices), len(items)+1, 4, 4)
    results = {}
    for name, batch in zip(choices, scores, strict=True):
        for calibrate in (False, True):
            key = name + ('_calibrated' if calibrate else '')
            labels, stable = select(batch, calibrate)
            summary = summarize(labels, stable)
            results[key] = dict(labels=labels, stable=stable, summary=summary)
            print(key, summary)
    report = dict(format='spora-ui-action-choice-v1', synthetic=True, scores=raw, results=results,
                  prefix=evidence['stages']['learned']['head'], scripts=audit.digest(Path(__file__)),
                  prompts=pilot.fingerprint(texts), source=audit.digest(folder / 'result.json'))
    if verify:
        if saved != report:
            raise ValueError('Action choice replay mismatch')
    else:
        with path.open('x', encoding='utf-8') as stream:
            json.dump(report, stream, indent=2, allow_nan=False)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ('source', 'spoken_dir', 'folder'):
        parser.add_argument(arg, type=Path)
    parser.add_argument('--verify', action='store_true')
    args = parser.parse_args()
    run(args.source, args.spoken_dir, args.folder, args.verify)
